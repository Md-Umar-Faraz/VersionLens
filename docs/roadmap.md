# Approximate 30-day roadmap

This is a sequence of measurable milestones, not a promise of production readiness
on a fixed date. Start with one library and two releases; expand only after proving
version isolation and retrieval quality.

| Days | Deliverable | Exit criterion |
| --- | --- | --- |
| 1–3 | Foundation and scope | Local API/UI verified, CI configured, library and two releases chosen |
| 4–8 | Versioned ingestion | Repeatable snapshots, migrations, provenance, section-aware chunks, idempotency tests |
| 9–13 | Retrieval baseline | CPU embeddings, lexical and exact vector search, enforced corpus filter, evaluation set |
| 14–18 | Hybrid retrieval | Fusion benchmarked against both baselines; zero cross-version evidence in tests |
| 19–23 | Local answer generation | Approved model benchmark, bounded context, citations, abstention and timeout behavior |
| 24–27 | Product workflow | Version selector, question/answer flow, source inspection, useful loading/error states |
| 28–30 | Hardening and demo | Reproducible setup, integration tests, measured latency/quality, documented tradeoffs and demo |

Before downloading AI dependencies or a model, verify Python 3.13 wheels, available
disk space, memory budget and model licensing; agree on the download. Keep embeddings
on CPU initially and cap generation concurrency. Do not add a reranker, queue or
approximate vector index without a measured benefit.

Milestone 4 now implements the database schema, transactional indexing, embedding
provider contracts and exact scoped semantic search. Offline fixtures and real
PostgreSQL tests establish version/profile isolation. The saved-document token
audit found one of seven default chunks over the baseline's input limit; see
[the audit and implementation limits](embeddings.md).

Milestone 5 adds PostgreSQL keyword retrieval and weighted RRF, with populated-schema
migration checks and deterministic ranking/evaluation fixtures. Technical-identifier
parser limitations and synthetic metrics are documented in [hybrid retrieval](hybrid-retrieval.md).

Milestone 6 adds local generation contracts, bounded evidence selection, citations,
abstention and the answers API. Deterministic tests cover the orchestration and
transport contracts; real inference is still pending explicit approval. See
[local answer integration](ollama-integration.md).

Next: explicitly approve model/runtime provisioning and live embedding/Ollama smoke
tests, then establish a representative version-specific retrieval and answer
evaluation set. Compare retrieval baselines, claim support and abstention before
tuning defaults or adding a frontend answer workflow.
