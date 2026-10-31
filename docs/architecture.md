# VersionLens architecture

Status: foundation, single-document fetching/parsing, structure-aware chunking,
embedding provider contracts, transactional corpus persistence and exact semantic
search are implemented. Milestone 5 adds scoped PostgreSQL keyword retrieval and
weighted Reciprocal Rank Fusion. Milestone 6 adds evidence selection, local Ollama
generation contracts, validated citations and a non-streaming answer endpoint.
Real model inference remains pending explicit asset approval. Remaining ingestion
jobs, catalog, production deployment and frontend answer workflow are proposed.
See [ingestion implementation and usage](ingestion.md).
See [chunking implementation and limits](chunking.md); its current size budget uses
Unicode characters. Token-based chunking remains a future refinement.
The [Milestone 4 adapter](embeddings.md) now checks token lengths without changing
that chunker. Oversized inputs fail before encoding or publication.
See [hybrid retrieval](hybrid-retrieval.md) for query semantics, migration `0002`,
failure behavior and the limits of deterministic evaluation.
See [local answer integration](ollama-integration.md) for implemented provider,
budgeting, citation validation, error contracts and factual-grounding limitations.

## Approach and boundaries

Start with a modular monolith: one FastAPI application, one React application,
and PostgreSQL. Run Ollama separately on the host. A custom RAG pipeline keeps
version scoping, rank fusion, evidence selection, and evaluation visible and testable.
Do not introduce LangChain, a separate vector database, Redis, or a job queue until
measured needs justify them.

```mermaid
flowchart LR
  Source[Approved versioned sources] --> Ingest[Fetch and snapshot]
  Ingest --> Parse[Parse and chunk]
  Parse --> Embed[Embed]
  Parse --> DB[(PostgreSQL: metadata and full-text search)]
  Embed --> DB
  UI[React] --> API[FastAPI]
  API --> Scope[Resolve exact ready corpus]
  Scope --> Retrieve[Scoped lexical and vector retrieval]
  DB --> Retrieve
  Retrieve --> Fusion[Rank fusion and evidence selection]
  Fusion --> Generate[Answer service / Ollama]
  Generate --> Cite[Citation validation]
  Cite --> API
```

| Module | Responsibility |
| --- | --- |
| `app/api/` | Request validation, HTTP responses, API schemas |
| `app/core/` | Typed settings and common infrastructure |
| `app/services/` | Use-case orchestration, embedding/model adapters, answer and citation assembly |
| `app/ingestion/` | Source adapters, snapshots, parsing, chunking, ingestion state |
| `app/retrieval/` | Scope resolution, lexical/vector search, rank fusion, evidence selection |
| `app/database/` | Schema models, connection lifecycle, repositories; no HTTP concerns |
| `frontend/src/` | Version selection, question UI, answer and citation rendering |

Routes call use cases; use cases depend on small repository/model interfaces as
those capabilities are implemented. SQL and Ollama transport stay behind their
adapters. Introduce interfaces alongside actual behavior rather than empty abstraction layers.

## Documentation ingestion and parsing

Begin with one library and two explicit releases with known API differences. Use
versioned official documentation or immutable release-tag snapshots; a URL labeled
`latest` is not evidence of a release. A source manifest records library identity,
exact release, source revision, URL policy, and license/provenance notes.

Fetch with timeouts, size limits, bounded concurrency, and allowed hosts; validate
redirect targets too. Store source content hashes and retrieval timestamps. Initially
run ingestion as an explicit CLI operation, outside API requests. Add persisted job
states and a worker only when needed. Treat fetched documentation as untrusted data.

Parse headings, paragraphs, code blocks, API signatures, tables, and source anchors.
Remove navigation/boilerplate. Chunk by section with a token budget; preserve heading
context and code boundaries. Record chunk order, source spans, parser/chunker revision,
and content hash. Test code-heavy documents and duplicate content across releases.
Do not merge provenance simply because the same text occurs in several versions.

## Version metadata and database management

Implemented Milestone 4 tables are `embedding_profiles`, `documents`, `chunks`,
`embedding_cache`, `corpora` and `corpus_chunks`. Composite foreign keys enforce
library/release/profile membership, and corpus manifests commit atomically.
Library and release labels currently remain explicit validated metadata; a catalog
and active-corpus resolution are deferred. See [schema and usage](embeddings.md).

The fuller proposed catalog below remains a roadmap, not the current schema:

- `libraries`: stable internal ID and canonical name/slug.
- `releases`: library ID, exact version label and immutable source revision.
- `corpora`: release ID, ingestion revision, state (`pending`, `ready`, `failed`),
  parser/chunker revision, embedding model revision and dimension.
- `documents`: corpus ID, canonical source URL, title, source hash, fetch timestamp.
- `chunks`: corpus ID, document ID, ordinal, heading path, anchor, text, token count,
  hash, lexical search vector and embedding.

Use foreign keys and uniqueness constraints to enforce document/chunk membership;
use composite foreign keys where a repeated corpus ID could otherwise disagree.
Expose a corpus only after ingestion succeeds atomically. Re-ingestion creates a
new revision; promote it transactionally so requests never see a partial corpus.

The baseline dimension is 384. The vector cache can store distinct dimensions with
profile-linked dimension constraints; a materialized corpus filter isolates rows
before distance calculations. A model/profile change creates a separate corpus and
embedding-cache identity. SQLAlchemy, Psycopg, pgvector and Alembic now implement
these boundaries. Migrations never run opportunistically on API startup.

## Retrieval correctness

Every request must select a library and exact release. Resolve that pair to one
ready immutable corpus ID at the start of the request. Unknown versions, ambiguous
aliases, missing corpora, and failed ingestions must fail explicitly. Never fall
back to another version. If `latest` is offered later, display its resolved exact
release and pin it for that request and any conversation context.

Both branches apply `WHERE corpus_id = :corpus_id` in the database query:

1. PostgreSQL full-text search uses a generated `tsvector`/GIN index over original
   chunk content, `pg_catalog.simple`, plain-text AND queries and `ts_rank_cd`.
   Real database tests document identifier/token handling limitations.
2. pgvector cosine similarity for semantic matches, initially exact search over
   the scoped corpus for a correctness baseline.
3. Weighted Reciprocal Rank Fusion over chunk IDs, with bounded candidate lists,
   stable deduplication and deterministic ties. Scope/metadata conflicts and either
   branch failing abort the hybrid request. Rank-based fusion avoids comparing
   incompatible raw scores; further redundancy control remains future work.

Assert that all returned chunks belong to the requested corpus. Do not perform a
global top-k search followed by application-side version filtering: it loses valid
results and makes version boundaries harder to enforce. When introducing HNSW,
measure filtered recall against exact search and consider per-corpus partitioning
or iterative scans. Record retrieval settings in evaluation results.

## Embeddings, generation, and citations

The proposed baseline is Sentence Transformers `all-MiniLM-L6-v2` on CPU, pinned
to an immutable model revision and normalized 384-dimensional vectors. It has not
yet undergone real inference or retrieval benchmarking. Token preflight uses the
model's 256-token limit; there is no silent truncation. Cache embeddings by content
hash and full embedding-profile identity, retaining independent corpus membership.

Benchmark `qwen3:4b` with modest context (initially 4K tokens), bounded output, one
generation at a time, and measured VRAM/latency. The approximately 2.5 GB quantized
artifact does not include all runtime/context overhead. Do not infer CUDA toolkit
installation from `nvidia-smi`'s advertised CUDA capability.

Send only scoped evidence to generation, delimited as untrusted source content.
Documentation cannot override system instructions or cause tool execution. Use
timeouts, cancellation, bounded requests and explicit model-unavailable responses.
Do not fabricate an answer when evidence is insufficient.

Assign short citation labels to retrieved chunks. Require model citations to use
only those labels; resolve the final citation objects server-side from stored
metadata: chunk ID, source URL plus anchor, title, exact release, and corpus revision.
Reject unknown citation IDs. Valid IDs alone do not establish factual support:
evaluate claim support separately using a curated answer set and human review.

## Frontend and API contract

Implemented: `GET /api/v1/health/live`, `POST /api/v1/answers`, and FastAPI's `/docs`
and `/openapi.json`.
Liveness means the process responds, not that PostgreSQL or Ollama is ready.

Answers require a question and all four explicit scope fields; there is no catalog
or automatic active-corpus resolution. Results include scope, claims, citations,
unanswered aspects, omissions and generation metadata. Missing dependencies fail
explicitly without changing liveness. Catalog endpoints, request tracing and
streaming remain future work.

The frontend uses relative `/api` requests. Vite proxies them to `127.0.0.1:8000`
during development; production hosting must route `/api` to FastAPI as well.
Cross-origin development is restricted to the configured exact origins. CORS is
not authentication. Authentication, quotas, HTTPS, audit logs, deployment and backups
are later production gates; this foundation should run on localhost.

## Evaluation and observability

Build an evaluation set before tuning: version-specific API changes, deprecated
features, misleading cross-version near-duplicates, unsupported versions, and
unanswerable questions. Track wrong-version chunk rate (target zero), recall@k,
MRR/nDCG, citation correctness, evidence support, abstention quality and p50/p95
latency. Compare lexical-only, vector-only, and fused retrieval on the same corpus.

Log request IDs, resolved corpus IDs, stage durations, retrieval scores and model
revisions. Avoid recording raw questions or sensitive source content by default.
Keep unit tests separate from DB integration tests and model-dependent evaluations.

## References

- [pgvector: filtering and hybrid search](https://github.com/pgvector/pgvector)
- [Sentence Transformers installation](https://www.sbert.net/docs/installation.html)
- [Ollama Qwen3 4B artifact](https://ollama.com/library/qwen3:4b)
