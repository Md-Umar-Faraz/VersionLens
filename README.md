# VersionLens

**Version-aware AI documentation assistant.** Select a library, exact release, and
corpus revision, ask a technical question, and receive an answer strictly grounded
in that release's documentation with verified verbatim citations.

Current stage: **local end-to-end application complete & database-hardened
(through Milestone 17)**. Production cloud deployment (Render + Neon PostgreSQL,
Docker packaging, and public API rate limiting/auth) is planned for Milestone 18
and has **not** been deployed yet.

## Implemented Capabilities

- **Full-stack React + FastAPI workflow:** Select a library version and corpus
  revision, submit a question, view loading/error states, and inspect structured
  answers, source citations, and explicit abstentions.
- **Safe documentation ingestion & parsing:** Approved-host HTML/Markdown fetcher
  with SSRF protections (`PublicResolver`, redirect/credential blocking),
  whitespace-preserving HTML parser, and structure-aware chunking with exact
  library/version metadata.
- **Pinned local embeddings:** Lazy CPU Sentence Transformers adapter
  (`sentence-transformers/all-MiniLM-L6-v2`, `384`-dim, `local_files_only=True`,
  SHA-256 tokenizer verification). No weights are downloaded automatically.
- **PostgreSQL + pgvector storage & immutable revisions:** Transactional indexing
  with additive pre-publication validation, composite foreign keys, generated
  full-text `search_vector` with GIN index (Alembic migration `0002 (head)`), and
  `/api/v1/corpora/revisions` preferring clean-parser revisions while retaining
  legacy revisions.
- **Version-isolated hybrid retrieval:** Scoped pgvector cosine similarity and
  two-stage parameterized keyword search fused with Reciprocal Rank Fusion (RRF)
  and whole-chunk evidence selection.
- **Grounding & citation safeguards:** Exact verbatim quotation verification,
  strict Pydantic schemas (`extra="forbid"`, `strict=True`), bounded validation
  retries, selective premise guard, redacted diagnostics, and explicit
  `insufficient_evidence` abstentions.
- **Dual generation providers:**
  - **Ollama** local generation (`qwen3:4b`, configurable `keep_alive`).
  - **OpenRouter** hosted generation (`openrouter/free` router or pinned `:free`
    models, opt-in `reasoning_effort`, zero automatic paid fallback).
- **Production database hardening (Milestones 16–17):**
  - Read-only PostgreSQL runtime role (`versionlens_app`: `SELECT` only across all
    tables; no `CREATE`, `INSERT`, `UPDATE`, `DELETE`, or superuser privileges).
  - Separate administrative connection (`VERSIONLENS_ADMIN_DATABASE_URL`) required
    for Alembic migrations, `scripts/reindex_corpora.py`, and isolated evaluation
    schemas — never inherited by FastAPI or silently falling back to the runtime URL.
  - FastAPI lifespan-managed shared SQLAlchemy engine with configurable bounded
    pool settings (`database_pool_size`, `database_max_overflow`), `pool_pre_ping`,
    hidden SQL parameters, and graceful shutdown disposal after in-flight work.
- **API security hardening & Neon PgBouncer compatibility (Milestone 18, Phase 2):**
  - Optional `X-API-Key` guard on `POST /api/v1/answers` (`VERSIONLENS_API_KEY`, constant-time `hmac.compare_digest`), keeping health/corpus endpoints public and remaining open when unset.
  - Concurrency-safe in-memory per-client sliding-window rate limiter (`5/min`, `20/UTC day`, bounded `4096` clients) and separate global daily generation cap (`35/UTC day`) returning HTTP `429` with `Retry-After`.
  - Safe client IP resolution (`VERSIONLENS_TRUST_PROXY_HEADERS=false` ignores forwarded headers; `true` validates `True-Client-IP`, then `CF-Connecting-IP`, then right-to-left non-internal `X-Forwarded-For`, normalizing IPv4-mapped IPv6 via `ipaddress`).
  - Baseline HTTP security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-store` on `/api` responses, including error/OPTIONS responses).
  - Neon PgBouncer compatibility toggle (`VERSIONLENS_DATABASE_PGBOUNCER=true` omits startup `options`, disables Psycopg 3 prepared statements, and applies `SET LOCAL` statement/lock timeouts per transaction).
- **Health endpoints:**
  - `GET /api/v1/health/live` — dependency-independent process liveness.
  - `GET /api/v1/health/ready` — verifies PostgreSQL, `pgvector`, Alembic revision,
    and active generation provider (`ollama` or `openrouter`).

## Current Limitations & Pending Deployment Work

- **Not yet deployed or tested against live Render/Neon:** Docker containerization
  (`backend/Dockerfile`, `.dockerignore`), Linux CPU lockfile
  (`backend/requirements-prod-linux.lock`), and Render Blueprint (`render.yaml`)
  are prepared and verified locally, **but controlled staging must still verify**
  Render `/api/*` rewrite routing, actual visitor-IP header preservation across the
  Static Site hop, live Neon PgBouncer queries, real answer-request memory, and
  OOM/restart telemetry.
- **Single-worker / in-memory quota boundary:** Per-client rate limits and the
  global UTC daily generation cap (`35/day` default) are stored in memory inside
  a single FastAPI worker. They reset on process restart and require running
  with `--workers 1` (multi-worker scaling would require an external store).
- **512 MB free-tier memory headroom is marginal:** Local `--memory=512m` Linux
  container tests measured **`403.8 MiB` cgroup `memory.peak`** and
  **`553.0 MiB` process `VmHWM`** during CPU `all-MiniLM-L6-v2` batched embedding
  only (without full live RAG requests, Neon TLS, or OpenRouter response buffering).
  Do not treat this as proof of production safety under real traffic; monitor OOMs
  in controlled staging.
- **Frontend cold-start UX polish pending:** Loading copy currently mentions a
  "local answer" regardless of provider, and raw internal document/chunk IDs are
  displayed in citations.

## Architecture

```text
React + TypeScript + Vite + Tailwind (frontend/)
        |  relative /api/v1/* calls
        v
FastAPI backend (backend/app/) — lifespan-managed SQLAlchemy Engine
  |-- GET  /api/v1/health/live       Process liveness
  |-- GET  /api/v1/health/ready      DB, pgvector, Alembic & provider readiness
  |-- GET  /api/v1/corpora           Published ready scopes
  |-- GET  /api/v1/corpora/revisions Revisions with clean/preferred flags
  |-- POST /api/v1/answers           Hybrid retrieval + grounded generation
        |                                  |
        v                                  v
PostgreSQL 17 + pgvector           Ollama (local) or OpenRouter (hosted)
  runtime role: versionlens_app (SELECT only)
  admin role:   versionlens (migrations / indexing only)
```

See [architecture and correctness rules](docs/architecture.md),
[environment inspection](docs/environment.md), [roadmap](docs/roadmap.md),
[ingestion](docs/ingestion.md), [chunking](docs/chunking.md),
[embeddings and database setup](docs/embeddings.md),
[hybrid retrieval and migration 0002](docs/hybrid-retrieval.md), and
[local answers](docs/ollama-integration.md).

```text
VersionLens/
  frontend/                     React, TypeScript, Vite, Tailwind, Vitest
    src/                        App, API client, CorpusSelector, QuestionForm, AnswerPanel
    src/__tests__/              Vitest + React Testing Library unit/integration tests
  backend/
    app/
      api/                      FastAPI routes, lifespan runtime, and response schemas
      core/                     Validated Pydantic Settings (runtime vs. admin DB URL)
      database/                 Schema, catalog, pgvector/FTS repository, engine & health
      ingestion/                SSRF-safe fetcher, HTML/MD parsers, and chunker
      retrieval/                Semantic/keyword search, RRF, and evidence selection
      services/                 Embeddings, indexing, answers, Ollama & OpenRouter providers
    migrations/                 Alembic revisions (0001, 0002) using admin DB URL
    tests/                      Offline unit + isolated PostgreSQL integration tests
    pyproject.toml          Dependencies, pytest, and mypy strict configuration
    Dockerfile              Linux x86_64 CPU-only production backend container
    requirements-dev.lock       Development Python dependency snapshot
    requirements-embeddings.lock  Optional resolved Windows CPU embedding runtime
    requirements-prod-linux.lock  Hash-verified Linux x86_64 CPU-only prod lock
  docs/                     Design and milestone documentation
  scripts/                  verify.py, reindex_corpora.py, evaluate_rag.py, init-db.sql
  .github/workflows/ci.yml      Backend (ruff, mypy, pytest), frontend (test, build), Compose
  .github/workflows/database.yml  Manual PostgreSQL integration workflow
  .dockerignore                 Docker context exclusions (excludes secrets, tests, dev caches)
  compose.yaml                  Local PostgreSQL 17 + pgvector container
  render.yaml                   Render Blueprint (backend Docker + static site rewrites)
  ruff.toml                     Shared Python lint/format settings
```

## Local Setup (Windows PowerShell)

Use Python 3.13 and Node `>=22.12.0` (tested tool details in
[environment.md](docs/environment.md)). Commands run from the repository root
unless stated otherwise.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements-dev.lock
.\.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e backend
Push-Location frontend
npm.cmd ci --ignore-scripts
Pop-Location
```

On Linux/macOS use `.venv/bin/python` and `npm`. Calling the venv interpreter
and `npm.cmd` avoids changing PowerShell execution policy.

Start the backend in terminal 1:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

Start the frontend in terminal 2:

```powershell
Set-Location frontend
npm.cmd run dev
```

Open **http://127.0.0.1:5173** (API docs at **http://127.0.0.1:8000/docs**).
The frontend calls relative `/api/v1/*` paths through Vite's development proxy.
Production hosting must configure equivalent `/api` routing; `vite preview` alone
does not proxy `/api` to FastAPI.

## Configuration

Copy the example files (never commit real `.env` files):

- **Root `.env`** (from `.env.example`): Docker Compose settings only
  (`POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_PORT`).
- **`backend/.env`** (from `backend/.env.example`):
  - `VERSIONLENS_DATABASE_URL` — runtime connection (use the read-only
    `versionlens_app` role; do **not** place admin credentials here).
  - `VERSIONLENS_DATABASE_POOL_SIZE` (default `5`, range `1–20`),
    `VERSIONLENS_DATABASE_MAX_OVERFLOW` (default `5`, range `0–20`), and
    `VERSIONLENS_DATABASE_PGBOUNCER` (default `false`; set `true` for Neon
    PgBouncer `-pooler` endpoints so `statement_timeout` / `lock_timeout` use
    `SET LOCAL` instead of startup parameters).
  - **API protection & proxy trust:**
    - `VERSIONLENS_API_KEY` — optional `X-API-Key` secret for `POST /api/v1/answers`
      (unset by default for open local/demo access; never embed in frontend JS or `VITE_*`).
    - `VERSIONLENS_TRUST_PROXY_HEADERS` (default `false`) — keep `false` when
      directly exposed; enable only behind a trusted reverse proxy (e.g., Render).
    - `VERSIONLENS_ANSWER_RATE_LIMIT_ENABLED` (`true`),
      `VERSIONLENS_ANSWER_RATE_LIMIT_PER_MINUTE` (`5`),
      `VERSIONLENS_ANSWER_RATE_LIMIT_PER_DAY` (`20`), and
      `VERSIONLENS_ANSWER_GLOBAL_DAILY_CAP` (`35`, resets at UTC midnight or restart).
  - `VERSIONLENS_ENVIRONMENT` (`local`, `test`, or `production`).
  - `VERSIONLENS_CORS_ORIGINS` — JSON array of exact HTTP(S) origins.
  - `VERSIONLENS_GENERATION__PROVIDER` (`ollama` or `openrouter`),
    `VERSIONLENS_GENERATION__MODEL`, `VERSIONLENS_GENERATION__BASE_URL`,
    `VERSIONLENS_GENERATION__KEEP_ALIVE`, `VERSIONLENS_GENERATION__VALIDATION_RETRIES`,
    `VERSIONLENS_GENERATION__PREMISE_GUARD`, and optional
    `VERSIONLENS_GENERATION__REASONING_EFFORT`.
  - `OPENROUTER_API_KEY` — required only when `provider=openrouter` (backend only,
    never exposed to the browser).
- **Administrative operations** (Alembic migrations, `scripts/reindex_corpora.py`,
  and `scripts/evaluate_rag.py --isolated-clean-parse`) explicitly require
  `VERSIONLENS_ADMIN_DATABASE_URL` in the command's session environment and fail
  with a clear error if unset (they never fall back to `VERSIONLENS_DATABASE_URL`).

## Local PostgreSQL + pgvector Setup

Copy `.env.example` to `.env` and set a strong `POSTGRES_PASSWORD`, then:

```powershell
docker compose config --quiet
docker compose up -d db
docker compose ps
docker compose exec db psql -U versionlens -d versionlens -c "SELECT extversion FROM pg_extension WHERE extname = 'vector';"
```

`scripts/init-db.sql` enables `pgvector` only on first volume initialization.
Changing `POSTGRES_PASSWORD` in `.env` does not rotate an existing volume's
database password. Use `docker compose down` to stop containers while preserving
the `postgres_data` volume; avoid `down -v` unless you intend to delete all
local data.

Apply migrations explicitly with the administrative connection:

```powershell
$env:VERSIONLENS_ADMIN_DATABASE_URL = "<admin-postgresql+psycopg-url>"
.\.venv\Scripts\python.exe -m alembic -c backend/alembic.ini upgrade head
Remove-Item Env:VERSIONLENS_ADMIN_DATABASE_URL
```

## Verification & Testing

Run the combined local verification script:

```powershell
.\.venv\Scripts\python.exe scripts\verify.py
```

Or run individual checks:

```powershell
.\.venv\Scripts\python.exe -m ruff check backend scripts
.\.venv\Scripts\python.exe -m ruff format --check backend scripts
.\.venv\Scripts\python.exe -m mypy --config-file backend/pyproject.toml
Push-Location backend
..\.venv\Scripts\python.exe -m pytest -p no:cacheprovider
Pop-Location
Push-Location frontend
npm.cmd test
npm.cmd run build
Pop-Location
```

To include PostgreSQL integration tests, set `VERSIONLENS_TEST_DATABASE_URL` to a
dedicated isolated test database (never the main `versionlens` database).
Tests never start containers, download models, or call live LLM providers.

CI (`.github/workflows/ci.yml`) runs backend Ruff, Mypy, offline Pytest, frontend
Vitest (`npm test`), frontend typecheck + production build (`npm run build`), and
`docker compose config --quiet`. PostgreSQL integration checks run via the
manually triggered `.github/workflows/database.yml` workflow.

## Dependency Policy

`backend/pyproject.toml` declares supported ranges; `backend/requirements-dev.lock`
is a version snapshot for development (not hash-verified or production-minimal).
`backend/requirements-embeddings.lock` captures the Windows x64 CPU embedding
runtime, while `backend/requirements-prod-linux.lock` provides the hash-verified
Linux x86_64 CPU-only production dependency set (`--require-hashes`).
Frontend dependencies and integrity hashes are pinned in `frontend/package-lock.json`
and installed with `npm ci`.

## Next Milestone

Milestone 18 (Phases 4–5): frontend cold-start/UX polish, followed by Neon/Render
staging verification (live proxy headers, `/api/*` rewrite routing, and RAG E2E).
