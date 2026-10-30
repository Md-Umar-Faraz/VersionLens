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

The next implementation step is a database schema and ingestion fixture for the
chosen library/releases. Define version-isolation tests before adding generation.
