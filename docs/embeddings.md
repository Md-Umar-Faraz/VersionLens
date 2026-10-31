# Embeddings and vector persistence (Milestone 4)

This milestone adds explicit Python services for local embeddings, transactional
corpus indexing and semantic search. It adds no HTTP route, frontend behavior,
LLM, answer generation, comparison, lexical search or hybrid retrieval. Existing
fetching, parsing and chunking remain unchanged.

This page records Milestone 4. [Milestone 5](hybrid-retrieval.md) now adds lexical
search/RRF and migration `0002`, preserving the semantic interface and original
records. Apply the current migration head when setting up the database.

## Token audit before implementation

On 2026-10-31, the only saved live document available in this workspace was the
Python asyncio page fetched in Milestone 2. Its parsed output was re-chunked with
the unchanged Milestone 3 implementation. This is a one-document audit, not a
representative retrieval benchmark.

- Source: `https://docs.python.org/3.13/library/asyncio.html`
- Source hash: `ae9501cc117a30fae342f7719004ad3c1129b6fc7cb9764f55c1731355495f18`
- Explicit fixture metadata: `python`, `3.13.18` (the saved page title).
- Model: `sentence-transformers/all-MiniLM-L6-v2`.
- Pinned revision: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
- Tokenizer SHA-256: `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037`.
- Counts include special tokens, with truncation and padding disabled.

| Character budget / overlap | Chunks | Over 256 tokens | Minimum | Maximum |
| --- | ---: | ---: | ---: | ---: |
| 2000 / 200 (existing defaults) | 7 | **1** | 5 | **501** |
| 800 / 80 | 9 | **0** | 5 | 201 |
| 600 / 60 | 11 | 0 | 5 | 157 |
| 400 / 40 | 14 | 0 | 5 | 96 |

Default token counts in document order: `50, 501, 116, 11, 5, 10, 145` (median 50).
The audit downloaded tokenizer/configuration files only, no model weights.
The saved JSON and tokenizer remain ignored local artifacts, not bundled fixtures.

To reproduce from those artifacts, from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/audit_chunk_tokens.py .cache/ingestion-smoke.json --encoding cp1252 --tokenizer .cache/minilm-tokenizer/tokenizer.json --library python --version 3.13.18
.\.venv\Scripts\python.exe scripts/audit_chunk_tokens.py .cache/ingestion-smoke.json --encoding cp1252 --tokenizer .cache/minilm-tokenizer/tokenizer.json --library python --version 3.13.18 --max-chars 800 --overlap-chars 80
```

`cp1252` is explicit because the previously saved Windows CLI output used that
encoding. New UTF-8 files use the audit script's default encoding. This command
never fetches documentation or downloads a tokenizer.

The local adapter checks every input against 256 tokens **before encoding**.
Indexing checks the whole candidate corpus before its first embedding batch;
oversized chunks cause `InputTooLong` and publish nothing. Queries are checked too.
No truncation, silent skipping, automatic re-chunking, or window-vector averaging
is performed. Use `ChunkingConfig(max_chars=800, overlap_chars=80)` as a starting
point for this particular source, then audit again. Character budgets cannot
guarantee token fit, especially for code or other languages. Milestone 3 defaults
and all existing chunk identities remain unchanged.

## Model and dependencies

The proposed baseline is a CPU-only Sentence Transformers encoder producing
384-dimensional, L2-normalized float vectors. It is an English short-text baseline,
not yet a benchmarked winner for technical documentation. Model licensing is
Apache-2.0; review source-document licensing separately.

Direct database versions resolved as Python 3.13 Windows wheels:
SQLAlchemy 2.0.55, Psycopg/binary 3.3.6, pgvector 0.4.2 and Alembic 1.20.1.
`requirements-dev.lock` includes these plus tokenizer 0.23.3 for offline audits
and tests. All pre-existing dependency pins were retained.

`requirements-embeddings.lock` is a **resolved, not runtime-verified**, optional
Windows CPython 3.13 snapshot: Sentence Transformers 6.2.0, Transformers 5.22.1,
PyTorch 2.15.0 and their dependencies. The optional runtime and model weights were
not installed/downloaded for this milestone. The Python packages are substantially
larger than the ordinary backend stack. Review the platform-specific CPU wheel
selection before installing; the Windows snapshot is not a Linux/CUDA lock.

After separately approving the runtime installation, its command is:

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend/requirements-embeddings.lock
```

Model acquisition is a separate explicit operation, not part of installation,
API startup or tests. Provision the pinned Hugging Face snapshot into the configured
cache, including its tokenizer, configuration, pooling module and safetensors
weights. This milestone intentionally supplies no automatic download command.

`SentenceTransformerProvider` imports/loads Sentence Transformers only on its
first nonempty embedding call. Token preflight loads only the tokenizer. Both
paths use `local_files_only=True`, no authentication token, and the exact revision.
The tokenizer file hash is checked; weights use safetensors with remote code
disabled. The CPU device is explicit. The configured cache is a trusted local
artifact store, not user-uploaded model code. Missing assets or runtime packages
raise `ModelUnavailable` rather than attempting network access.

Profiles fingerprint model/revision, tokenizer hash, dimension, token limit,
normalization, preprocessing and adapter/runtime revision. Runtime versions are
checked by the baseline adapter; changing them requires an intentional profile
revision and evaluation. Input is exactly `chunk.content`; heading paths and source
parts remain metadata. One provider instance is intended for serial use by one
worker; concurrent model execution and cancellation are not implemented.

## Database and migrations

Use the existing PostgreSQL 17 + pgvector Compose service. Its loopback binding,
named volume, password requirement and 1 GB / 2 CPU limits are unchanged. Starting
it or pulling its image requires explicit approval. It is independent of the
disposable database used for integration tests.

The root `.env` configures Compose. Set `VERSIONLENS_DATABASE_URL` separately in
the process environment or ignored `backend/.env`, using the `postgresql+psycopg`
driver and URL-encoded credentials. There is no default password. Settings redact
the URL; SQL logging is disabled and driver parameters are hidden in errors.
Connect/pool waits and SQL/lock waits are bounded. Remote deployments should
configure certificate-verifying TLS and restricted roles; the Compose bootstrap
user is for local development.

Once the database is explicitly provisioned:

```powershell
.\.venv\Scripts\python.exe -m alembic -c backend/alembic.ini upgrade head
.\.venv\Scripts\python.exe -m alembic -c backend/alembic.ini current
```

`scripts/init-db.sql` enables the vector extension only for a new Compose volume.
For an existing database without it, a privileged administrator must provision
the extension explicitly. Alembic manages application tables, not ownership of
this shared extension. The initial migration is frozen DDL and does not import
mutable application table definitions. API startup never creates tables.

| Table | Purpose |
| --- | --- |
| `embedding_profiles` | Immutable profile definition and dimension |
| `documents` | Document ID, library, exact release, canonical document URL |
| `chunks` | Existing chunk IDs and complete serialized metadata/content/source parts |
| `embedding_cache` | One normalized vector per profile and content hash |
| `corpora` | Immutable manifest/revision, library/release/profile and publication state |
| `corpus_chunks` | Chunk-to-corpus membership and corresponding cached embedding |

Composite foreign keys enforce document/version and corpus/profile membership.
The vector column supports multiple dimensions, but each row's dimension is
constrained against its profile and actual vector length. Vectors must be finite,
nonzero and normalized; application checks and database constraints reject invalid
data. Embedding reuse never merges source or release membership.

`IndexingService.index` accepts one complete, contiguous chunk set per document,
all in one exact library/release. It preserves the existing IDs; it does not infer
release authenticity. Limits are 10,000 chunks and a bounded 32 Mi-character input
accounting budget. Empty input returns `None` without loading a model or publishing
an empty corpus. Duplicate chunk IDs, inconsistent hashes, incomplete indexes and
mixed versions fail explicitly.

A deterministic manifest plus caller-supplied ingestion revision and profile
defines the corpus ID. Identical reprocessing returns the same ready corpus
without embedding again. A changed manifest/revision creates another immutable
corpus. Existing chunk IDs cannot be repurposed for changed metadata.

Embedding computation occurs before the publication transaction. Publication uses
a PostgreSQL transaction and per-corpus advisory lock; all rows and the transition
to `ready` commit together, or all writes roll back. Readers cannot observe pending
work. Uniqueness constraints deduplicate concurrent publishers; concurrent first
attempts may compute the same vector redundantly before one wins publication.
The first committed cached vector is retained, never overwritten by rounding
differences. There is no durable job queue, partial-progress cache or active-corpus
alias in this milestone.

## Python usage

After explicitly provisioning the database, optional runtime and model cache:

```python
from app.core.config import Settings
from app.database.connection import create_database_engine
from app.database.postgres import PostgresVectorRepository
from app.retrieval.semantic import SemanticSearch
from app.services.embeddings.local import SentenceTransformerProvider
from app.services.indexing import IndexingService

settings = Settings()
engine = create_database_engine(settings)
provider = SentenceTransformerProvider(
    settings.embedding_cache_dir, settings.embedding_batch_size
)
repository = PostgresVectorRepository(engine)
try:
    # chunks: existing DocumentChunk records, explicitly audited for token fit.
    scope = IndexingService(provider, repository).index(chunks, revision="snapshot-1")
    if scope is not None:
        hits = SemanticSearch(provider, repository).search(
            "How do I schedule an asyncio task?", scope, top_k=5
        )
        for hit in hits:
            print(hit.score, hit.chunk.chunk_id, hit.chunk.source_url)
finally:
    engine.dispose()
```

Persist the returned `CorpusScope` with its library, version, corpus ID and profile
ID if another process needs it. Callers must supply all four for retrieval. There
is no implicit latest-version resolution or global fallback. Unknown/mismatched
scope raises `CorpusNotFound`; it is not an empty successful result.

Search computes exact cosine similarity over a SQL-materialized, already filtered
corpus. It never retrieves global top-k and then filters in Python. Mixed-dimension
profiles cannot reach the same distance calculation. Scores are `1 - cosine
distance` (similarity, not confidence); ties use chunk ID and top-k is 1–100.
Approximate indexes, relevance thresholds and ranking-quality claims are deferred.

## Verification and limitations

Verified on 2026-10-31 with Python 3.13.14 on Windows:

| Check | Result |
| --- | --- |
| Existing API/configuration/ingestion/chunking regression tests | 206 passed |
| Embedding adapter and vector contracts | 30 passed |
| Indexing and offline pipeline/search tests | 27 passed |
| Database configuration/SQL/migration contract tests | 8 passed |
| Real PostgreSQL integration tests | 12 passed |
| Full suite with dedicated database and warnings as errors | **283 passed, no skips** |
| Default service-free verification | 271 passed, 12 explicitly skipped |
| Ruff lint and formatting | Passed, 42 Python files formatted |
| Strict mypy | Passed, 17 application files |
| Dependency consistency, TypeScript/Vite build, Compose validation | Passed |
| Git whitespace check and workflow YAML parsing | Passed |

The separately approved disposable test server ran PostgreSQL 17.11 and pgvector
0.8.7, image digest
`sha256:ac08538c6f8b9904c33c8224c5e5706dbe760aca29db1d096972b4052c22a75d`.
It used loopback binding, a generated temporary password, 1 GB / 2 CPU limits and
temporary in-memory database storage. The container was removed after testing;
the application's named database volume was not used. The downloaded image stays
cached. Test runs initially exposed a fixture-cleanup assertion and Windows
temporary-directory ownership conflict; both were corrected before the passing run.
These results do not establish model quality or successful GitHub Actions execution.

```powershell
.\.venv\Scripts\python.exe scripts/verify.py
.\.venv\Scripts\python.exe -m pytest backend/tests -p no:cacheprovider -W error
.\.venv\Scripts\python.exe -m mypy --config-file backend/pyproject.toml
```

Ordinary tests make no external requests, download no models and start no services.
They use deterministic fake providers, a test-only memory repository, a tiny local
tokenizer fixture and mocked model-loading boundaries. These verify contracts and
isolation, not real model quality or throughput.

Real database tests require `VERSIONLENS_TEST_DATABASE_URL` pointing to a dedicated
database whose name ends in `_test`, with pgvector already enabled. The fixture
creates and removes only randomly named `versionlens_test_*` schemas. Never point
tests at the application database. With no test URL these tests visibly skip.

```powershell
# Set VERSIONLENS_TEST_DATABASE_URL securely before running; do not put passwords in Git.
.\.venv\Scripts\python.exe -m pytest backend/tests/test_postgres_integration.py -p no:cacheprovider -W error
```

Tests cover actual migrations, schema consistency, persistence across connections,
cosine ranking, mixed dimensions, scope foreign keys, cache reuse, rollback,
invisible pending publication and concurrent idempotency. Strict mypy covers new
application modules and settings, plus the existing chunker. Third-party pgvector
typing and the dynamic model-library boundary do not provide full static guarantees.

Remaining limitations: no real model execution/quality evaluation yet; token
overflow requires explicit re-chunking; model CPU work has no hard process deadline;
indexing stages all vectors in memory before committing; no resumable ingestion,
corpus deletion/garbage collection or release catalog; no production authentication,
backup/restore verification or deployment role setup. Metadata labels cannot prove
that documentation actually belongs to the claimed release.

References: [model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
[Sentence Transformers API](https://sbert.net/docs/package_reference/sentence_transformer/model.html),
[pgvector](https://github.com/pgvector/pgvector),
[pgvector Python](https://github.com/pgvector/pgvector-python).
