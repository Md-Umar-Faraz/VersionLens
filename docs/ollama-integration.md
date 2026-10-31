# Local grounded answers (Milestone 6)

Implemented from checkpoint `120b980` on Python 3.13.14. This milestone adds an
answer service and `POST /api/v1/answers` above the existing hybrid retriever.
It does not change ingestion, chunking, indexing, database migrations, ranking,
embedding profiles, or the frontend. No additional dependency is required.

## Flow and boundaries

1. Validate a question and explicit `CorpusScope`: library, exact release, corpus
   ID and embedding-profile ID. Moving version aliases are still rejected.
2. Call the existing `HybridSearch.search(question, scope, top_k=10)`. Each branch
   retains its existing candidate limits, filtering, ranking and failure behavior.
3. Revalidate result scope and chunk library/version, content hashes, source-part
   reconstruction and ranks. Select at most five whole chunks in result order.
4. Send the question, library/version, selected headings and original chunk text
   to the configured local generation provider. No external sources or chat history
   are added, and no scope is expanded.
5. Validate structured claims, evidence labels and exact supporting excerpts.
   Assemble answer text and citations from those validated records.

`GenerationProvider.generate(GenerationRequest)` is asynchronous and returns a
provider-neutral `GenerationResult`. `AnswerService` accepts this protocol and a
small hybrid-search protocol; deterministic fakes replace both in ordinary tests.
`OllamaProvider` owns transport, while evidence selection and answer validation
remain outside it. Standalone semantic and keyword retrieval remain usable.

## Request and response

The following is a request **shape**, not usable corpus IDs. Obtain real IDs from
the existing indexing service. The scope must match the configured embedding
provider's profile; there is no automatic provider or version substitution.

```json
{
  "question": "How do I schedule a coroutine?",
  "scope": {
    "library_name": "python",
    "version": "3.13.18",
    "corpus_id": "corpus_<64 lowercase hexadecimal characters>",
    "profile_id": "profile_<64 lowercase hexadecimal characters>"
  }
}
```

The non-streaming JSON result includes:

- `status`: `answered` or `insufficient_evidence`; the latter is a successful
  abstention, distinct from provider or retrieval errors.
- `scope`, `answer`, structured `claims` with evidence labels and exact quotes,
  and `unanswered` aspects. Partially supported answers explicitly list gaps.
- `citations`: server-owned evidence labels, exact scope, full original
  `DocumentChunk`, retrieval rank and RRF score. The chunk preserves document/chunk
  IDs, library/version, URL/path/anchor, heading path, content hash, index, original
  content and per-part source spans. Titles and fetch timestamps are not available
  through the current retrieval contract and are not invented.
- `selected_chunk_ids`, `omitted` chunk IDs/reasons, conservative
  `prompt_budget_units`, `prompt_revision`, and generation metadata (model name,
  preflight model digest and reported prompt/output token counts).

Citation labels such as `E1` are local to a request. Chunk IDs remain stable across
requests. Only labels cited by accepted claims become citations. Raw model JSON
is not returned. Unknown labels, fabricated excerpts, duplicate JSON keys, extra
schema fields, invalid Unicode/control characters and incomplete completions fail
validation. The API renders citation labels itself; labels in generated prose
are rejected.

The model's text is untrusted output, including Markdown/HTML or links inside
claims. Any future UI must render it safely; this milestone adds no renderer.

## Evidence and context budget

Defaults are a 4,096-token context, a 768-token output ceiling, and a 512-unit
template reserve. Input accounting adds UTF-8 bytes of system instructions,
serialized question/evidence and JSON schema. It uses one byte as one conservative
budget unit, rather than a character/4 heuristic. This is **not exact model
tokenization**, nor a universal guarantee across model templates. Replacement
providers must review this policy and the template reserve.

All text of a selected chunk is preserved, including code and existing overlap.
An oversized chunk is omitted with `context_budget`; a later smaller chunk can
still be included. `chunk_limit` and duplicate omissions are also reported. No
chunk is split, re-chunked, or silently truncated. Selection is deterministic and
does not interpret RRF scores as calibrated confidence.

An oversized question/instruction prompt is rejected. With no retrieved chunks,
the result is `insufficient_evidence` / `no_matches`. If no whole chunk fits, it is
`insufficient_evidence` / `context_budget`. Neither case calls generation. Otherwise
the model may abstain with `model_abstained`; an answered result requires claims
and supporting references. The existing embedding query limit is separately
enforced before generation; the baseline allows 256 wordpieces, without truncation.

Reported token usage is checked against configured context/output limits, and
length-terminated completions are rejected. These checks cannot independently
prove that Ollama never truncated input internally. The conservative budget and
template assumptions still need validation with the approved real model.

## Ollama transport and configuration

Use the existing project environment. `aiohttp` and Pydantic are already pinned;
there is no Ollama SDK, new package, framework or global Python change.

Optional `backend/.env` settings (never commit the real environment file):

```dotenv
VERSIONLENS_GENERATION__BASE_URL=http://127.0.0.1:11434
VERSIONLENS_GENERATION__MODEL=qwen3:4b
VERSIONLENS_GENERATION__CONTEXT_TOKENS=4096
VERSIONLENS_GENERATION__OUTPUT_TOKENS=768
VERSIONLENS_GENERATION__TIMEOUT_SECONDS=120
```

The origin must use HTTP, a numeric loopback address (`127.0.0.1` or `::1`) and an
explicit port, without credentials, URL suffixes or paths. DNS names, remote hosts,
redirects, environment proxies and cookies are not used. HTTP is deliberately
limited to loopback; remote/TLS deployment is outside this adapter's scope.

On an answer request, the adapter reads `/api/tags` and `/api/show` to check the
exact configured model is installed and completion-capable, record its digest,
and reject remote-model metadata. Cloud-named model tags are rejected. It then
calls `/api/chat` with `stream=false`, `think=false`, a JSON schema, temperature
zero, explicit context/output limits, and `keep_alive=0` to request unloading after
generation. It never calls pull/run/download endpoints or substitutes another model.

Requests share a 120-second generation-stage deadline, including metadata checks;
connections are limited to five seconds. Responses are limited to 256 KiB each,
read incrementally, and must be uncompressed JSON. No retries or silent fallbacks
occur. Raw response bodies and private chained errors are not exposed in API errors.

The configured model tag is checked and its digest recorded before inference; this
is not an atomic digest-pinning guarantee if another process changes the tag during
a request. The local Ollama installation is a trusted service boundary.

## Lifecycle, concurrency and errors

Importing/starting FastAPI initializes no database connection, HTTP session, model
load, migration or generation call. Liveness remains independent of dependencies.
The answer runtime lazily composes the existing repository, embedding provider,
hybrid service and Ollama adapter on first use. Missing database configuration
returns an explicit unavailable error.

Run one API worker for this baseline. One answer operation is admitted per process;
concurrent calls receive HTTP 503 without an unbounded queue. Synchronous retrieval
runs in a worker thread, preserving serial ownership of the embedding provider.
Caller cancellation does not release admission while that work is still running.
The active operation completes or reaches its provider/database deadline, and
shutdown waits for it before disposing the engine. CPU model work is not forcibly
preempted. This is not cross-process coordination or a guarantee about Ollama work
submitted by other clients or continuing after a transport timeout.

| HTTP | Condition |
| --- | --- |
| 200 | Answer or explicit insufficient-evidence result |
| 404 | Retrieval reports no ready corpus for the exact scope |
| 422 | Invalid request, question embedding limit, or oversized prompt |
| 503 | Busy runtime, unavailable model/runtime/service, or retrieval failure |
| 504 | Ollama generation deadline expired |
| 502 | Invalid citations/schema, incomplete output or other generation failure |

`HybridSearch` remains unchanged. Known chained embedding/corpus errors are mapped
at the API boundary; all other branch failures abort the answer without degradation.

## Model recommendation and provisioning boundary

The baseline candidate is Ollama `qwen3:4b`, Q4_K_M, approximately 2.5 GB, with
thinking disabled. The inspected RTX 4050 Laptop has 6 GB VRAM and the machine has
16 GB RAM. Artifact size excludes runtime/KV-cache overhead: fit, throughput,
latency and answer quality have **not** been established.

No model has been downloaded or invoked by this milestone. Ollama, PostgreSQL and
API services were not started. The optional pinned Sentence Transformers runtime
and embedding weights are also still unprovisioned. A live hybrid-to-answer test
requires separately approved provisioning, an indexed ready corpus, and explicit
approval for real inference. No external API credentials are required.

## Verification and remaining limits

Run the existing offline verification command from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/verify.py
```

Tests use deterministic generation fixtures and mocked HTTP transport. Coverage
includes scope propagation, all scope dimensions, provenance, exact excerpts,
abstention, malformed output, whole-code selection, byte budgets, local-only URL
validation, deadlines, unavailable models, API errors, lazy startup, cancellation,
and an indexing-to-hybrid-to-answer integration with fake embeddings. Existing
Milestones 1–5 regressions remain in the full suite. The 25 real PostgreSQL tests
explicitly skip without an approved dedicated test database URL.

Verification completed on **2026-11-01** (Asia/Calcutta):

| Check | Result |
| --- | --- |
| Full Pytest suite, warnings treated as errors | **434 passed, 25 skipped** (459 collected) |
| New Milestone 6 test cases | 115 passed |
| Existing offline regression cases | 319 passed |
| Dependency consistency (`pip check`) | Passed |
| Ruff lint / format | Passed; 64 Python files formatted |
| Strict mypy | Passed; 33 source files |
| Frontend TypeScript / Vite build | Passed |
| Compose configuration validation | Passed; no containers started |
| Whitespace validation (`git diff --check`) | Passed |

The verification script completed all checks through the frontend build, then
Windows sandbox permissions blocked the Docker executable. Its final Compose-only
check was rerun successfully with read-only approval outside the sandbox. The
script's original exit code was therefore 1, while every individual verification
check passed. The 25 skipped tests are 12 vector/indexing and 13 full-text/migration
PostgreSQL cases; they were not rerun against a live database in this milestone.
No real Ollama or embedding inference was performed. There were no package installs,
model downloads, service starts, commits or pushes.

These tests establish program behavior, not real-model retrieval or answer quality.
Exact quotes and valid citations do not establish semantic entailment; the model
can still make unsupported claims, miss relevant evidence or abstain incorrectly.
Instruction/data separation is not proof of prompt-injection immunity. There is
no entailment judge, confidence calibration, conversation memory, external tools,
streaming, authentication, answer persistence or frontend answer UI in this milestone.

References: [Ollama chat API](https://docs.ollama.com/api/chat),
[structured output](https://docs.ollama.com/capabilities/structured-outputs), and
[Qwen3 4B model listing](https://ollama.com/library/qwen3:4b).
