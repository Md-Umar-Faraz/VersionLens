# Hybrid retrieval (Milestone 5)

Milestone 5 adds independent keyword search and weighted Reciprocal Rank Fusion
(RRF). Existing semantic retrieval, ingestion, chunking, embedding profiles and
indexing behavior remain unchanged. There is no new HTTP endpoint, frontend,
LLM generation, automatic re-chunking or model download.

## Keyword retrieval

PostgreSQL builds `chunks.search_vector` as a stored generated `tsvector`:

```sql
to_tsvector('pg_catalog.simple'::regconfig, coalesce(payload ->> 'content', ''))
```

The column has a GIN index. It derives only from the original chunk content;
URLs, version labels and other metadata are not added as keywords. Heading text
already present in content is indexed, but ancestor heading paths are not injected.
The explicit configuration avoids dependence on `default_text_search_config`.
No Python dependencies, PostgreSQL extensions beyond existing pgvector, custom
dictionaries, language stemmers or external search services were added.

Queries use bound `plainto_tsquery('pg_catalog.simple', query)` and `@@`; all parsed
query terms must match. `ts_rank_cd` ranks matching rows, with chunk ID breaking
ties. Scores are PostgreSQL cover-density ranks, not BM25 or calibrated confidence.
SQL joins the exact ready corpus and its membership, filtering by library, exact
version, corpus ID and embedding-profile ID **before ranking and limiting**.
It never computes a global top-k and filters afterward. The planner can use the
GIN index; small scoped corpora may appropriately use other scan plans.

### Observed technical-identifier behavior

These lexemes were measured against PostgreSQL 17.11, using its built-in `simple`
configuration. Positions are omitted from this table for readability:

| Source text | Lexemes |
| --- | --- |
| `asyncio.create_task` | `asyncio.create`, `task` |
| `max_workers` | `max`, `workers` |
| `await asyncio.sleep(0)` | `await`, `asyncio.sleep`, `0` |
| `client.get_user(user_id=42)` | `client.get`, `user`, `id`, `42` |
| `3.13.18` | `3.13.18` |

Both document and query use the same parser, so tests retrieve the expected
documentation for these complete expressions. This is **not literal code search**:

- `max_workers` also matches `max workers`; underscores are boundaries here.
- `run()` and `run` have equivalent parsed queries; parentheses are not syntax checks.
- Dots can remain within host-like tokens. Do not assume `create_task`, `task`
  and `asyncio.create_task` have identical matching behavior.
- `simple` lowercases but does not stem: `workers` does not match `worker`.
- `3.13` is not a prefix/range match for `3.13.18`.
- Punctuation-only input may produce no lexemes and no keyword matches.
- Plain text does not interpret quotes, `OR` or `-` as a web-search language.
  Terms are combined with AND, so long natural-language questions can have low
  lexical recall, particularly because `simple` retains common words.
- There is no fuzzy matching, identifier-aware splitting, phrase-query interface
  or version-number interpretation. PostgreSQL's own lexeme/position limits apply
  to unusually long tokens/documents; no general code-parser guarantee is made.

These limitations are intentional baseline behavior, covered by real database
tests rather than a Python imitation of PostgreSQL's parser.

## Fusion and configuration

`HybridSearch` accepts two `RankedRetriever` implementations. Normally these are
the existing `SemanticSearch` and the new `KeywordSearch`. The keyword repository
has a separate protocol; existing `VectorRepository` implementations need not
implement keyword search unless used as that branch.

```python
from app.database.postgres import PostgresVectorRepository
from app.retrieval import HybridConfig, HybridSearch, KeywordSearch, SemanticSearch

# engine, provider and scope are explicitly configured Milestone 4 objects.
repository = PostgresVectorRepository(engine)
semantic = SemanticSearch(provider, repository)
keyword = KeywordSearch(repository)
hybrid = HybridSearch(
    semantic, keyword,
    HybridConfig(semantic_candidates=50, keyword_candidates=50,
                 rrf_k=60, semantic_weight=1.0, keyword_weight=1.0),
)
result = hybrid.search("asyncio.create_task", scope, top_k=5)
for hit in result.hits:
    print(hit.rank, hit.chunk.chunk_id, hit.chunk.source_url, hit.rrf_score)
    print(hit.semantic_rank, hit.keyword_rank, hit.semantic_score, hit.keyword_score)

# Both standalone interfaces remain available.
semantic_hits = semantic.search("schedule a coroutine", scope, top_k=5)
keyword_hits = keyword.search("asyncio.create_task", scope, top_k=5)
```

For a chunk occurring in either candidate list:

```text
RRF = semantic_weight / (rrf_k + semantic_rank)
    + keyword_weight  / (rrf_k + keyword_rank)
```

Ranks start at 1. A missing branch contributes zero, and its rank/raw score in the
result is `None`. Raw cosine and keyword scores are retained for inspection, but
never directly added. The final score is an ordering mechanism, not confidence.

`HybridConfig` is immutable and validated: candidate counts 1–100 per branch,
`rrf_k` 1–10,000, finite positive weights up to 1,000. Zero weight is rejected;
use the standalone interface when intentionally using only one branch. Final
`top_k` is 1–100, default 5. Fewer results can be returned if the deduplicated
candidate union is smaller. Candidate limits bound recall; defaults are not tuned.

Within each branch, duplicate chunk IDs retain the first occurrence, then unique
ranks are assigned contiguously. Across branches, a chunk gets at most one
contribution from each branch. The complete immutable chunk metadata must agree
for repeated IDs, otherwise fusion fails. Equal final scores sort by chunk ID.
Different chunks with identical content remain distinct because their provenance
and positional identity may differ.

`HybridResult` contains the exact `CorpusScope`, effective configuration, algorithm
revision `weighted-rrf-v1` and immutable hits. Each hit carries the original
`DocumentChunk` (document/chunk IDs, library/version, heading path, source URL,
content/hash, index and source parts), final rank/score and both branch ranks/scores.

## Isolation and failures

The same scope is sent to both branches. The semantic branch continues to verify
provider/profile compatibility and token limits. Keyword search also requires
the exact embedding-profile-scoped corpus even though it loads no model. Returned
scope and chunk library/version are checked before fusion. No latest-version or
other-corpus fallback exists.

- Blank, oversized, invalid Unicode or binary-control queries are rejected before
  either branch is called. The hybrid/keyword text bound is 64,000 characters;
  the semantic model's token bound may be substantially smaller.
- Keyword search with no matches is an empty tuple. Hybrid still uses successful
  semantic candidates. This is an empty branch, not recovery from a failure.
- If both branches are empty, the hybrid result contains no hits.
- Unknown or pending scope raises `CorpusNotFound` in standalone keyword search.
- Any branch exception, including model unavailability, token overflow or database
  failure, raises `RetrievalError` for the complete hybrid request. Its chained
  cause preserves diagnostics; public messages do not include raw queries or SQL.
- There is no silently degraded success. Direct lexical search remains usable
  without an embedding model; hybrid intentionally requires both branches to work.

Branches run sequentially, preserving the existing provider's serial ownership.
Database timeout settings continue to apply per statement. No new end-to-end
deadline or worker concurrency was introduced. Ready corpora are immutable, so
both branch reads refer to the same snapshot identity without active-corpus races.
Semantic nearest-neighbor results are not proof that the corpus answers a question;
no relevance threshold or answerability claim is introduced.

## Migration 0002

Migration `0001_vector_corpora.py` is unchanged. After explicitly provisioning the
database and configuring its URL, apply the additive migration:

```powershell
.\.venv\Scripts\python.exe -m alembic -c backend/alembic.ini upgrade head
```

`0002` adds only the generated search column and GIN index. Existing rows receive
derived search vectors; future inserts populate them automatically. Chunk hashes,
IDs, content, embeddings, membership and corpus manifests are not changed. No
re-embedding or re-indexing through the application is needed.

Adding a stored generated column and building a normal GIN index processes existing
data and takes table locks. Plan a maintenance window for a populated database;
this is not a zero-downtime migration. It is never run during API startup. The new
repository schema expects migration head before indexing/keyword use.

Downgrading to `0001` removes only the new index and generated column. Stop using
Milestone 5 indexing/keyword code before downgrading. The migration integration
test populates `0001` using the Milestone 4 publication path, snapshots all six
tables, upgrades to `0002`, verifies every original row and semantic result,
checks derived values, verifies idempotent re-indexing, and downgrades/re-upgrades
while comparing the original data again.

## Deterministic evaluation and verification

The controlled fixture has three queries (`cancel_task`, `max_workers`,
`read_bytes`), nine same-version chunks and three misleading chunks in a different
version. Each query has two explicitly labeled relevant chunks: an identifier
reference and a paraphrase. Assigned synthetic vectors deliberately make the
semantic and keyword branches complementary. Both use two candidates and final
top-k is two. Actual PostgreSQL full-text ranking and vector search are exercised.

| Branch | Mean Recall@2 | MRR@2 | Wrong-version hits |
| --- | ---: | ---: | ---: |
| Semantic | 0.5 | 1.0 | 0 |
| Keyword | 0.5 | 1.0 | 0 |
| Hybrid | 1.0 | 1.0 | 0 |

This demonstrates the intended mechanics on a deliberately constructed fixture.
It does **not** establish real-model retrieval quality, general superiority of
hybrid retrieval, or tuned production defaults. Real embedding-model validation
and a representative held-out documentation dataset remain future work.

Run standard verification from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/verify.py
```

With an explicitly configured dedicated `VERSIONLENS_TEST_DATABASE_URL` ending in
`_test`, the same suite also runs real PostgreSQL checks. Tests never start a
container or fetch a model themselves. Without that URL, database tests visibly
skip. The shared fixture uses randomly named schemas and drops only its own schema.
The existing manually triggered database CI workflow discovers all new tests.

Verified on 2026-10-31 with Python 3.13.14 on Windows and a separately approved
disposable PostgreSQL 17.11 / pgvector 0.8.7 server:

| Check | Result |
| --- | --- |
| Full suite with real database, warnings as errors | **344 passed, no skips** |
| New cases since Milestone 4 | 61 (47 hybrid, 1 SQL contract, 13 database) |
| Default verification without a test database URL | 319 passed, 25 explicitly skipped |
| Ruff lint / formatting | Passed; 50 Python files formatted |
| Strict mypy | Passed; 21 application files |
| Dependency consistency, TypeScript/Vite, Compose configuration | Passed |
| Git whitespace checks | Passed |

The test container used loopback networking, a temporary password, temporary
database storage and 1 GB / 2 CPU limits. It was removed afterward; the application
database volume was not used. No model or dependency downloads occurred. The
existing GitHub Actions workflows were not executed remotely.

Milestone 5 adds no dependency changes. Ingestion, chunking, model loading,
semantic-search behavior, frontend code and Compose configuration are preserved.

References: [PostgreSQL query/ranking behavior](https://www.postgresql.org/docs/17/textsearch-controls.html),
[generated search columns and indexes](https://www.postgresql.org/docs/17/textsearch-tables.html),
[text-search dictionaries](https://www.postgresql.org/docs/17/textsearch-dictionaries.html).
