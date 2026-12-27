# VersionLens — Controlled Staging Deployment Runbook

> **Preparation Status:** This runbook documents the verified deployment architecture and controlled staging procedure for **Render (Free Tier)** + **Neon PostgreSQL (Free Tier)** + **OpenRouter (₹0 free inference)**. Commands below are written for **Windows PowerShell** (unless explicitly labeled `Linux / Container`) and **must not** be executed against cloud providers without explicit approval.

---

## 1. Architecture

```text
Browser
  │  HTTPS (relative /api/v1/*)
  ▼
Render Static Site: versionlens-web (Cloudflare + Render Edge)
  │  /* ──────────► /index.html (React + Vite SPA assets)
  │  /api/* ──────► External Rewrite (Reverse Proxy)
  ▼
Render Web Service: versionlens-api (Docker, 512 MB / 0.5 CPU, --workers 1)
  │  • SecurityHeadersMiddleware + CORSMiddleware
  │  • AnswerAdmissionGuard (X-API-Key, 5/min & 20/UTC-day IP, 35/UTC-day global)
  │  • CPU SentenceTransformerProvider (baked all-MiniLM-L6-v2, HF_HUB_OFFLINE=1)
  ├──► Neon PostgreSQL 17 + pgvector (Pooled -pooler, SSL, versionlens_app SELECT-only)
  └──► OpenRouter API (https://openrouter.ai/api/v1, openrouter/free, ₹0 free tier)
```

### Component Responsibilities & Network Boundaries
- **Frontend (`versionlens-web`):** Pure static SPA bundle (`frontend/dist`). Issues relative `/api/v1/*` HTTP requests only; contains zero API keys or database URLs.
- **Query Embeddings:** Computed inside `versionlens-api` on CPU using the baked `sentence-transformers/all-MiniLM-L6-v2` snapshot (`revision: 1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, `384` dims, `HF_HUB_OFFLINE=1`, `local_files_only=True`). Zero runtime downloads.
- **Vector + Full-Text Retrieval:** Executed over TLS (`sslmode=require`) against Neon PostgreSQL using the read-only `versionlens_app` role via PgBouncer transaction pooling (`VERSIONLENS_DATABASE_PGBOUNCER=true`).
- **Answer Generation:** External HTTPS call from `versionlens-api` to OpenRouter using `OPENROUTER_API_KEY` and `openrouter/free` (with `reasoning.effort=none`, zero automatic paid fallback). Local Ollama is disabled automatically when `provider=openrouter`.
- **Administrative / Migration Boundary:** Neon `CREATE EXTENSION`, Alembic `upgrade head`, and corpus indexing/re-indexing run separately from developer workstations using a **direct (non-pooler)** admin URL (`VERSIONLENS_ADMIN_DATABASE_URL`), never injected into `versionlens-api`.

---

## 2. Render Service Creation (Manual Dashboard / Blueprint)

> **Important Subdomain Warning:** `render.yaml` sets the static-site `/api/*` rewrite destination to `https://versionlens-api.onrender.com/api/*`. Render subdomains are globally shared; if Render assigns a suffixed hostname (e.g., `versionlens-api-xxxx.onrender.com`), you **must** update both the `versionlens-web` rewrite destination and `VERSIONLENS_CORS_ORIGINS` (if used) after `versionlens-api` is provisioned.

### 2.1 Backend Web Service (`versionlens-api`)
- **Service Type:** Web Service (`runtime: docker`)
- **Plan:** `Free` (`512 MB` RAM, `< 1` shared CPU; `PORT` default `10000`)
- **Repository & Branch:** User GitHub repository, target release branch
- **Docker Context:** `.` (repository root — governed by `.dockerignore`)
- **Dockerfile Path:** `backend/Dockerfile`
- **Container Start Command (defined in `Dockerfile`):**
  `sh -c "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --timeout-graceful-shutdown 30"`
- **Health Check Path:** `/api/v1/health/live` *(returns HTTP `200` without touching Neon, OpenRouter, or the embedding model)*
- **Secrets (`sync: false` in Render Environment tab):** Configure `VERSIONLENS_DATABASE_URL`, `OPENROUTER_API_KEY`, optional `VERSIONLENS_API_KEY`, and `VERSIONLENS_CORS_ORIGINS` directly in the Render Dashboard — never commit values to Git.

### 2.2 Frontend Static Site (`versionlens-web`)
- **Service Type:** Static Site (`runtime: static`)
- **Plan:** Free
- **Root Directory:** `frontend`
- **Build Command:** `npm ci --ignore-scripts && npm run build`
- **Publish Directory:** `dist`
- **Redirects/Rewrites Order (strictly top-to-bottom):**
  1. `Source`: `/api/*` → `Destination`: `https://<actual-backend-host>.onrender.com/api/*` → `Action`: **Rewrite**
  2. `Source`: `/*` → `Destination`: `/index.html` → `Action`: **Rewrite** *(SPA fallback — must stay after `/api/*`)*

### 2.3 Verify Assigned Hostname & Rewrite Alignment
1. Deploy `versionlens-api` first and copy its exact `https://<assigned-host>.onrender.com` URL from the Render Dashboard (`RENDER_EXTERNAL_URL`).
2. Confirm `https://<assigned-host>.onrender.com/api/v1/health/live` returns JSON `{"status":"ok","service":"versionlens-api","version":"0.1.0"}`.
3. Verify `versionlens-web`'s `/api/*` Rewrite destination matches `https://<assigned-host>.onrender.com/api/*` (not `index.html`).

---

## 3. Neon Database Setup

1. Create a **Neon Free Tier** project (PostgreSQL `17`, region physically close to Render region to minimize TLS latency).
2. Keep the default database (or create `versionlens`). Neon provides **two** connection strings in its dashboard:
   - **Direct Connection (no `-pooler` suffix):** Required for `CREATE EXTENSION vector`, Alembic DDL migrations, `pg_restore`/`pg_dump`, and indexing.
   - **Pooled Connection (`-pooler` hostname suffix, PgBouncer transaction mode):** Required for FastAPI runtime (`VERSIONLENS_DATABASE_URL`) when `VERSIONLENS_DATABASE_PGBOUNCER=true`.
3. **TLS Enforcement:** Neon rejects unencrypted connections; ensure `sslmode=require` (as provided by Neon) is present on both direct and pooled URLs. Replace `postgresql://` with `postgresql+psycopg://` when setting `VERSIONLENS_*DATABASE_URL` so SQLAlchemy uses Psycopg 3.
4. **Role Separation:**
   - Keep Neon's project owner role (`<admin_role>`) strictly for migrations and indexing.
   - Create a separate least-privilege login role **`versionlens_app`** (`NOSUPERUSER`, `NOCREATEDB`, `NOCREATEROLE`, `NOINHERIT`, `NOREPLICATION`, `NOBYPASSRLS`) with `CONNECT` on the database, `USAGE` on `public`, `SELECT`-only across all 7 tables, and `ALTER DEFAULT PRIVILEGES ... GRANT SELECT` (detailed SQL in Section 5).
5. **Pool Sizing & Connection Limits:**
   - FastAPI runtime runs `--workers 1` with `VERSIONLENS_DATABASE_POOL_SIZE=3` and `VERSIONLENS_DATABASE_MAX_OVERFLOW=2` (at most `5` concurrent connections from Render, keeping Neon compute limits healthy).
   - Because `VERSIONLENS_DATABASE_PGBOUNCER=true`, SQLAlchemy omits startup `options=-c ...`, sets `prepare_threshold=None`, and enforces `statement_timeout` / `lock_timeout` per transaction via `SET LOCAL`.

---

## 4. Environment Variable Matrix

All backend settings are validated at startup by `backend/app/core/config.py` (`Settings`, prefix `VERSIONLENS_`).

> **Note on `EMBEDDING_CACHE_DIR`:** `Settings` uses `env_prefix="VERSIONLENS_"`. The supported environment variable name is **`VERSIONLENS_EMBEDDING_CACHE_DIR`** (bare `EMBEDDING_CACHE_DIR` is ignored by Pydantic Settings). Configure `VERSIONLENS_EMBEDDING_CACHE_DIR=/app/models/huggingface` (already baked into `backend/Dockerfile` and `render.yaml`).

> **Frontend:** Requires **zero** custom environment variables (`vite.config.ts` / `api.ts` uses relative `/api/v1/*`). Never place `OPENROUTER_API_KEY`, `VERSIONLENS_API_KEY`, or `VERSIONLENS_DATABASE_URL` in frontend `VITE_*` variables.

| Variable Name | Service | Req / Opt | Secret? | Expected Format / Allowed Values | Source & Render Configuration |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `VERSIONLENS_ENVIRONMENT` | `versionlens-api` | Required | No | `production` (`local` \| `test` \| `production`) | Fixed in `render.yaml` |
| `VERSIONLENS_DATABASE_URL` | `versionlens-api` | Required | **Yes** | `postgresql+psycopg://versionlens_app:<pw>@<ep-pooler>.neon.tech:5432/<db>?sslmode=require` | Neon **Pooled** URL for `versionlens_app`; enter in Render Dashboard (`sync: false`) |
| `VERSIONLENS_DATABASE_PGBOUNCER` | `versionlens-api` | Required (with `-pooler`) | No | `"true"` (`true` \| `false`) | Fixed `"true"` in `render.yaml` |
| `VERSIONLENS_DATABASE_POOL_SIZE` | `versionlens-api` | Optional (default `5`) | No | `"3"` (integer `1–20`) | Fixed `"3"` in `render.yaml` |
| `VERSIONLENS_DATABASE_MAX_OVERFLOW` | `versionlens-api` | Optional (default `5`) | No | `"2"` (integer `0–20`) | Fixed `"2"` in `render.yaml` |
| `VERSIONLENS_DATABASE_CONNECT_TIMEOUT` | `versionlens-api` | Optional (default `5`) | No | Integer `1–30` (seconds) | Default `5` sufficient |
| `VERSIONLENS_DATABASE_STATEMENT_TIMEOUT_MS` | `versionlens-api` | Optional (default `30000`) | No | Integer `100–120000` (ms) | Default `30000` sufficient (`SET LOCAL` in PgBouncer mode) |
| `VERSIONLENS_EMBEDDING_CACHE_DIR` | `versionlens-api` | Required | No | `/app/models/huggingface` | Baked in `Dockerfile` and `render.yaml` |
| `VERSIONLENS_EMBEDDING_BATCH_SIZE` | `versionlens-api` | Optional (default `16`) | No | Integer `1–64` | Default `16` sufficient |
| `VERSIONLENS_CORS_ORIGINS` | `versionlens-api` | Required if cross-origin | No | JSON array of exact HTTPS origins, e.g. `["https://<web>.onrender.com"]` (no `*` or trailing `/`) | Set in Render Dashboard (`sync: false`) to exact `versionlens-web` origin |
| `VERSIONLENS_TRUST_PROXY_HEADERS` | `versionlens-api` | Required on Render | No | `"true"` (behind Cloudflare/Render edge; keep `"false"` locally) | Fixed `"true"` in `render.yaml` |
| `VERSIONLENS_API_KEY` | `versionlens-api` | Optional | **Yes** | Random secret string (if set, enforced via `X-API-Key`; unset keeps demo open) | Optional in Render Dashboard (`sync: false`); never bundle in frontend |
| `VERSIONLENS_ANSWER_RATE_LIMIT_ENABLED` | `versionlens-api` | Optional (default `true`) | No | `"true"` | Fixed `"true"` in `render.yaml` |
| `VERSIONLENS_ANSWER_RATE_LIMIT_PER_MINUTE` | `versionlens-api` | Optional (default `5`) | No | `"5"` (integer `1–1000`) | Fixed `"5"` in `render.yaml` |
| `VERSIONLENS_ANSWER_RATE_LIMIT_PER_DAY` | `versionlens-api` | Optional (default `20`) | No | `"20"` (integer `1–100000`) | Fixed `"20"` in `render.yaml` |
| `VERSIONLENS_ANSWER_GLOBAL_DAILY_CAP` | `versionlens-api` | Optional (default `35`) | No | `"35"` (integer `1–100000`, UTC day) | Fixed `"35"` in `render.yaml` |
| `VERSIONLENS_GENERATION__PROVIDER` | `versionlens-api` | Required | No | `openrouter` (`ollama` \| `openrouter`) | Fixed `openrouter` in `render.yaml` |
| `VERSIONLENS_GENERATION__BASE_URL` | `versionlens-api` | Required | No | `https://openrouter.ai/api/v1` | Fixed in `render.yaml` |
| `VERSIONLENS_GENERATION__MODEL` | `versionlens-api` | Required | No | `openrouter/free` (or pinned `:free` model slug) | Fixed `openrouter/free` in `render.yaml` |
| `VERSIONLENS_GENERATION__REASONING_EFFORT` | `versionlens-api` | Optional (`None`) | No | `none` (`none` \| `minimal` \| `low` \| `medium` \| `high`) | Fixed `none` in `render.yaml` |
| `OPENROUTER_API_KEY` | `versionlens-api` | Required for answers | **Yes** | OpenRouter API key (`validation_alias="OPENROUTER_API_KEY"`) | Enter in Render Dashboard (`sync: false`) |
| `VERSIONLENS_ADMIN_DATABASE_URL` | **Local CLI only** | Required for migrations/reindex | **Yes** | `postgresql+psycopg://<admin_role>:<pw>@<direct-non-pooler>.neon.tech:5432/<db>?sslmode=require` | **NEVER set in Render runtime**; supply only per shell session |

*(Optional advanced `GenerationConfig` tuning supported if needed: `VERSIONLENS_GENERATION__OUTPUT_TOKENS`, `CONTEXT_TOKENS`, `TEMPLATE_RESERVE`, `TIMEOUT_SECONDS`, `RESPONSE_BYTES`, `VALIDATION_RETRIES`, `PREMISE_GUARD`.)*

---

## 5. Database Initialization and Migrations

Run these steps **in exact order** from Windows PowerShell **only after Neon project creation is approved**. Never put secrets in command history permanently or commit them.

1. **Create Neon project & obtain Direct (non-pooler) admin URL + target database name.**
2. **Store the direct libpq URL temporarily in current PowerShell session** (prompted securely via `Read-Host -AsSecureString` or environment input, never echoed):
   ```powershell
   # Supply Neon DIRECT URL (no -pooler) in session only
   $secAdmin = Read-Host "Enter Neon DIRECT psycopg URL (postgresql+psycopg://...)" -AsSecureString
   $bstr = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($secAdmin)
   $env:VERSIONLENS_ADMIN_DATABASE_URL = [System.Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr)
   [System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
   ```
3. **Enable `pgvector` and create the `versionlens_app` least-privilege role:**
   Run in Neon SQL Editor (or via Python/psycopg using `$env:VERSIONLENS_ADMIN_DATABASE_URL` with an in-memory 256-bit `secrets.token_hex(32)` password — never print password):
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;

   CREATE ROLE versionlens_app
       WITH LOGIN PASSWORD '<generated-256-bit-hex>'
       NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS;

   GRANT CONNECT ON DATABASE <db_name> TO versionlens_app;
   GRANT USAGE ON SCHEMA public TO versionlens_app;
   REVOKE CREATE ON SCHEMA public FROM PUBLIC;
   ```
4. **Run Alembic migrations using the administrative direct connection:**
   ```powershell
   .\.venv\Scripts\python.exe -m alembic -c backend/alembic.ini upgrade head
   ```
5. **Grant `SELECT`-only privileges on all 7 tables + future defaults** (execute as admin role in Neon):
   ```sql
   GRANT SELECT ON TABLE
       public.alembic_version,
       public.chunks,
       public.corpora,
       public.corpus_chunks,
       public.documents,
       public.embedding_cache,
       public.embedding_profiles
   TO versionlens_app;

   ALTER DEFAULT PRIVILEGES FOR ROLE <admin_role> IN SCHEMA public
       GRANT SELECT ON TABLES TO versionlens_app;
   ```
6. **Initialize and index the Python `3.12.16` and `3.13.18` `clean-v2` corpora (or restore verified clean corpora) using `VERSIONLENS_ADMIN_DATABASE_URL`:**
   ```powershell
   .\.venv\Scripts\python.exe scripts/reindex_corpora.py
   ```
   *(Confirmed: `scripts/reindex_corpora.py` calls `create_admin_database_engine(Settings())` and fails cleanly if `VERSIONLENS_ADMIN_DATABASE_URL` is absent.)*
7. **Verify counts and read-only runtime role boundaries cleanly:**
   Run read-only verification against `$env:VERSIONLENS_ADMIN_DATABASE_URL` and `$env:VERSIONLENS_DATABASE_URL` (for `versionlens_app`), confirming:
   - `alembic current` == `0002 (head)`
   - Expected `clean-v2` baseline counts (`corpora >= 2`, `documents = 4` for 2 releases x 2 URLs or `8` if legacy+clean restored, `embedding_profiles = 1`, `chunks > 0`, `embedding_cache = chunks`, `corpus_chunks = chunks`)
   - `versionlens_app` reports `rolsuper=f`, `rolcreatedb=f`, `rolcreaterole=f`, `rolbypassrls=f`, `SELECT` on all 7 tables, and `INSERT`/`CREATE TABLE` rejected with `InsufficientPrivilege`.
8. **Clear session admin credential immediately:**
   ```powershell
   Remove-Item Env:VERSIONLENS_ADMIN_DATABASE_URL -ErrorAction SilentlyContinue
   ```

---

## 6. Controlled Staging Smoke Tests

### Part A — Zero-Quota Verification Checklist (Does NOT call OpenRouter)
Execute against `https://<frontend>.onrender.com` and `https://<backend>.onrender.com`:

1. **Frontend Root (`GET https://<frontend>.onrender.com/`):** HTTP `200`, HTML root loads, Vite JS/CSS assets return HTTP `200`.
2. **Backend Direct Liveness (`GET https://<backend>.onrender.com/api/v1/health/live`):** HTTP `200` `{"status":"ok","service":"versionlens-api","version":"0.1.0"}` + headers `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`.
3. **Static Site `/api/*` Rewrite Liveness (`GET https://<frontend>.onrender.com/api/v1/health/live`):** HTTP `200` JSON (verifies rewrite did **not** fall back to `/index.html`).
4. **SPA Fallback (`GET https://<frontend>.onrender.com/nonexistent-route`):** HTTP `200` `/index.html`.
5. **Readiness & Neon DB / pgvector / Alembic (`GET https://<frontend>.onrender.com/api/v1/health/ready`):** HTTP `200` with `database.status == "ready"`, `pgvector == {"status":"ready","version":"0.8.7"}` (or installed Neon version), `migrations == {"status":"ready","current_revision":"0002","expected_revision":"0002"}`, `openrouter.api_key_configured == true`, and **no** secrets/URLs in response.
6. **Corpus & Revision Discovery (`GET https://<frontend>.onrender.com/api/v1/corpora` & `/revisions`):** HTTP `200`, lists ready `3.12.16` and `3.13.18` `clean-v2` corpora (`preferred: true`).
7. **API Authentication Check (if `VERSIONLENS_API_KEY` set):** `POST /api/v1/answers` without `X-API-Key` returns HTTP `401` (`code: "unauthorized"`) and consumes zero OpenRouter quota.
8. **CORS Preflight (`OPTIONS` with exact frontend `Origin`):** Returns `Access-Control-Allow-Origin` matching frontend origin and allows `X-API-Key`.
9. **Proxy Header Inspection (safe check):** Confirm in Render backend logs or controlled non-inference probe whether requests via `versionlens-web/api/*` carry visitor `True-Client-IP` vs proxy IP.

### Part B — Live Inference Verification Checklist (**Requires Explicit User Approval Before Execution**)
Only after user approves `1–2` live OpenRouter requests (staying well inside `35/UTC-day` cap and ₹0 free tier):
1. **Single Grounded Answer (`POST .../api/v1/answers`):** Ask `"What is asyncio.TaskGroup?"` against Python `3.13.18` `clean-v2` scope → HTTP `200`, `status: "answered"`, valid verbatim citations resolving to Python `3.13.18`, response rendered in React UI.
2. **Rate-Limit Verification (optional controlled burst on `/api/v1/answers` validation/429 check):** Confirm `Retry-After` + HTTP `429` if exercised; do **not** burn global quota unnecessarily.

---

## 7. Memory & Resource Monitoring

### Existing Verified Local Benchmark (Baseline Only — NOT Live RAG Proof)
- **Container Ceiling:** `--memory=512m --memory-swap=512m` (`0.5` CPU)
- **Cgroup v2 Peak (`memory.peak`):** **`403.8 MiB` / `512 MiB`** (`78.9%`) after app startup (`76.6 MiB`) + `all-MiniLM-L6-v2` load & repeated 12-item batches
- **Process Peak `VmHWM`:** **`553.0 MiB`** (includes shared mapped text pages)
- **Feasibility Verdict:** **`MARGINAL`**

Why local embedding numbers are **insufficient** as proof of live RAG stability:
- Live RAG requests additionally hold Psycopg 3 / Neon TLS connection buffers, SQLAlchemy JSONB retrieval payloads (`chunks`, `parts`, `citations`), `HybridSearch` Python structures, and OpenRouter HTTP/TLS response buffers (`output_tokens=768`).
- Repeated requests may increase Python allocator fragmentation toward Render's strict `512 MB` OOM limit.

### Staging Monitoring Metrics & Conservative Verification Sequence
Watch Render Metrics + Logs during staging:
1. **Startup duration** to `/api/v1/health/live` `200` (baseline ~1.6s locally + Render cold image pull).
2. **Idle RAM** after deploy + `/health/ready` (`< 150 MiB` expected).
3. **Peak RAM & OOM/Restart count** after **first** `/api/v1/answers` call (loads `all-MiniLM-L6-v2`) and after **1–2** follow-up answers.
4. **Neon connection count / pool health** (`pool_size=3, max_overflow=2`, watch for `QueuePool` timeouts or PgBouncer errors).
5. **Answer latency & failed generation count** (distinguishing Render `5xx`/OOM from OpenRouter `429`/`503`).
- *If `512 MB` OOMs occur in staging:* stop live traffic and document the finding; do **not** automatically upgrade to a paid tier without explicit user authorization.

---

## 8. Rollback & Recovery

> **Rule:** Never run destructive SQL (`DROP TABLE`, `TRUNCATE`, `docker volume rm`) during rollback.

| Failure Scenario | Immediate Safe Rollback / Recovery |
| :--- | :--- |
| **Failed App Deployment (`versionlens-api` or `versionlens-web`)** | Re-deploy previous known-good Render commit/image from Render **Events / Deploys** tab (application-only rollback; Neon DB untouched). |
| **Broken `/api/*` Rewrite (returns `index.html`)** | Verify `/api/*` rule order precedes `/*` and `destination` matches exact `versionlens-api` URL; re-save Rewrite rules in Render Static Site **Redirects/Rewrites** without redeploying backend. |
| **Incorrect Env Vars / `CORS` / Proxy Trust** | Fix env var in Render Dashboard → triggers clean zero-DB-change restart. If proxy headers behave unexpectedly across Static Site hop, revert `VERSIONLENS_TRUST_PROXY_HEADERS` or verify direct CORS setup; keep `global_daily_cap=35`. |
| **Invalid DB Connection (`versionlens-api` `/health/ready` 503)** | Verify Neon pooled `-pooler` URL + `sslmode=require` + `VERSIONLENS_DATABASE_PGBOUNCER=true` + `versionlens_app` credentials without altering DB data. |
| **Failed Alembic Migration (during manual admin run)** | Inspect transaction error before retrying (Alembic Postgres DDL runs transactionally per revision). Fix migration target cleanly or `alembic downgrade` only if tested against a non-prod Neon branch — never `DROP` populated tables blindly. |
| **Unexpected OOM Restarts (`512 MB` limit)** | Immediately confirm `--workers 1`, keep `pool_size=3`/`max_overflow=2`, pause public traffic (`VERSIONLENS_API_KEY` guard), and evaluate non-paid architectural mitigations or user-approved resource plan. |

---

## 9. Security Checklist

- [ ] `versionlens_app` has `SELECT` only across all 7 tables (`rolsuper=f`, `rolcreatedb=f`, `rolcreaterole=f`, `rolbypassrls=f`).
- [ ] `VERSIONLENS_ADMIN_DATABASE_URL` is **absent** from `render.yaml`, `Dockerfile`, and Render Dashboard.
- [ ] All DB URLs enforce `sslmode=require`.
- [ ] `VERSIONLENS_API_KEY` (if enabled) uses Render secret storage only, never Vite `VITE_*` or frontend JS.
- [ ] `VERSIONLENS_CORS_ORIGINS` lists exact HTTPS origin(s) only (never `*`).
- [ ] `VERSIONLENS_TRUST_PROXY_HEADERS=true` used only behind Render edge; `True-Client-IP` / `CF-Connecting-IP` validated, `X-Forwarded-For` parsed right-to-left skipping internal proxy CIDRs.
- [ ] Rate limits (`5/min`, `20/UTC-day` IP) + global cap (`35/UTC-day`) + atomic slot reservation active on `POST /api/v1/answers`.
- [ ] OpenRouter configured strictly on `openrouter/free` (₹0) with `reasoning_effort=none` and zero paid fallback.
- [ ] `.env`, `backend/.env`, dumps, and secrets remain absent from Git and Docker build context (`.dockerignore` + `.gitignore`).
