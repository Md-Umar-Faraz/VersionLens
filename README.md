# VersionLens

**Version-aware AI documentation assistant.** Select a library and release, ask a
technical question, and receive an answer grounded in that release's documentation.

Current stage: **foundation, single-document ingestion, and chunking**. The React UI
checks a FastAPI liveness endpoint. A separate ingestion module/CLI fetches approved
public HTML and Markdown documents. A pure chunker adds structure-aware chunks and
explicit library/version metadata. Versioned ingestion jobs, database
repositories, embeddings, retrieval, generation and citations remain unimplemented.
No model is bundled or downloaded automatically.

## Architecture

React + TypeScript + Tailwind communicate with a modular FastAPI backend.
PostgreSQL will provide metadata storage, full-text search and pgvector similarity
search. Ollama will serve the local generation model. Both retrieval branches must
filter by the exact selected corpus before ranking; no cross-version fallback.

See [architecture and correctness rules](docs/architecture.md),
[environment inspection](docs/environment.md), and the [30-day roadmap](docs/roadmap.md).
See [ingestion usage and request restrictions](docs/ingestion.md) for the new fetcher.
See [chunking and metadata preparation](docs/chunking.md) for Milestone 3.

```text
VersionLens/
  frontend/                 React, TypeScript, Vite, Tailwind
    src/                    Application shell and API client
  backend/
    app/
      api/                  HTTP routes and schemas
      core/                 Validated settings
      services/             Future use cases and model adapters
      ingestion/            Safe fetching, parsing, chunking, metadata and fetch CLI
      retrieval/            Future version-scoped hybrid search
      database/             Future repositories and models
    tests/                  API and configuration tests
    pyproject.toml          Dependency intent and Pytest configuration
    requirements-dev.lock   Exact development dependency versions
  docs/                     Architecture, environment and roadmap
  scripts/                  Verification and PostgreSQL initialization
  .github/workflows/ci.yml   Backend, frontend and Compose checks
  compose.yaml              Local PostgreSQL + pgvector only
  ruff.toml                 Shared Python lint/format settings for backend and scripts
```

## Local setup (Windows PowerShell)

Tested tool versions and PATH caveats are in [environment.md](docs/environment.md).
Use Python 3.13 and the existing Node installation. Commands below run from the
repository root unless stated otherwise. No global installs are needed.

The initial setup has already created `.venv` and installed project dependencies
in this workspace. For a fresh checkout, run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements-dev.lock
.\.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e backend
Push-Location frontend
npm.cmd ci --ignore-scripts
Pop-Location
```

Directly calling the virtual-environment interpreter avoids activating PowerShell
scripts. `npm.cmd` similarly avoids the blocked `npm.ps1` wrapper. Do not change
machine execution policy for this project. On Linux/macOS use `.venv/bin/python`
and `npm` instead.

Start the backend in terminal 1:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

Start the frontend in terminal 2:

```powershell
Set-Location frontend
npm.cmd run dev
```

Open **http://127.0.0.1:5173**. The UI should report **API connected · v0.1.0**.
API documentation is at **http://127.0.0.1:8000/docs**. Stop either process with
Ctrl+C. Database and Ollama are not required for this milestone.

The frontend calls `/api/v1/health/live` through Vite's `/api` proxy. Production
hosting must provide the same `/api` routing; `vite preview` alone does not connect
the built frontend to the backend.

## Configuration

Backend defaults work without an environment file. To override them, copy
`backend/.env.example` to `backend/.env`. `VERSIONLENS_ENVIRONMENT` accepts
`local`, `test`, or `production`; `VERSIONLENS_CORS_ORIGINS` is a JSON array of
exact HTTP(S) origins without trailing slashes. Environment variables override the
file. Unknown `.env` fields and invalid values fail at startup.

The root `.env` belongs to Docker Compose and is separate from backend settings.
All real `.env` files are ignored by Git. No API keys or paid services are required.

## Optional database setup — not run during foundation creation

This step pulls a PostgreSQL/pgvector image and starts a container. Run it only
when ready to begin database work. The initial foundation neither needs nor starts it.

Copy `.env.example` to `.env` and set `POSTGRES_PASSWORD` to your own strong password
before continuing. Compose rejects an empty password. Do not commit `.env`.

Docker is installed per-user on the inspected machine but is absent from this
terminal's PATH. Use its full path (or `docker` if already on your PATH):

```powershell
$docker = "$env:LOCALAPPDATA\Programs\DockerDesktop\resources\bin\docker.exe"
& $docker compose config --quiet
& $docker compose up -d db
& $docker compose ps
& $docker compose exec db psql -U versionlens -d versionlens -c "SELECT extversion FROM pg_extension WHERE extname = 'vector';"
```

The last command assumes the example database/user names; adjust it if changed.
The database binds to loopback only, persists data in a named volume, and has a
health check plus a 1 GB memory / 2 CPU limit for initial development. Tune limits
after measuring ingestion workloads. The `pg17` image tag tracks a PostgreSQL
major; pin a tested image digest before deployment.

`scripts/init-db.sql` enables pgvector only when the volume is first initialized.
It is not a migration system. Existing volumes do not rerun initialization scripts;
changing a password in `.env` also does not rotate an existing DB password.
Use migrations for future schema changes. `docker compose down` stops/removes
containers while retaining the volume. Avoid `down -v` unless you intend to delete
all local database data. The development database user is a bootstrap superuser;
create a restricted application role before deployment.

## Verification

From the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\verify.py
```

This checks installed Python dependency consistency, Ruff lint/formatting, Pytest,
strict mypy checking of chunking modules, TypeScript, the production frontend build,
and Compose syntax. It does not start
services. Compose validation uses a disposable placeholder only for parsing, never
for database creation, and does not print interpolated configuration.

Individual checks:

```powershell
.\.venv\Scripts\python.exe -m ruff check backend scripts
.\.venv\Scripts\python.exe -m ruff format --check backend scripts
Push-Location backend
..\.venv\Scripts\python.exe -m pytest
Pop-Location
Push-Location frontend
npm.cmd run build
Pop-Location
```

Tests cover the liveness contract, OpenAPI schema, unknown routes, allowed/rejected
CORS preflights, environment overrides, invalid settings, and documentation ingestion
with request-safety and parser failure cases. CI runs the same
foundation checks on Linux; the workflow is configured but has not been run on
GitHub yet. Database integration and model-dependent evaluations are deferred.

## Dependency policy

`backend/pyproject.toml` expresses supported ranges; `requirements-dev.lock` pins
the tested runtime, test, lint and build dependencies for development. It is a
version snapshot, not a hash-verified or production-minimal lock. Install from
the lock, then install the editable project without dependency resolution.
Regenerate the snapshot deliberately in a clean Python 3.13 virtual environment
after changes and rerun checks on Windows and CI. Frontend exact versions and
transitive integrity hashes are stored in `package-lock.json`; use `npm ci`.

FastAPI, Uvicorn, Pydantic and Pydantic Settings provide the API foundation.
aiohttp, Beautiful Soup and markdown-it-py provide documentation fetching and parsing.
Pytest, HTTPX, AnyIO's test plugin, Ruff and mypy are development tools. SQLAlchemy,
Psycopg, Alembic, pgvector's Python adapter, Sentence Transformers and PyTorch are deferred
until their corresponding features. No RAG framework or Ollama SDK is needed yet.

## Next milestone

Choose one library and two releases with demonstrably different APIs. Introduce
the versioned corpus schema, migrations and a small deterministic ingestion fixture,
then prove version isolation before adding embedding and generation models.
