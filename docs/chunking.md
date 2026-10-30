# Document chunking and metadata preparation

Milestone 3 adds a pure Python transformation from the existing `Documentation`
record to an immutable tuple of `DocumentChunk` records. It makes no network calls,
loads no model, and writes no database records. The fetching CLI remains unchanged.

## Use

```python
from app.ingestion import ChunkingConfig, DocumentChunker, DocumentMetadata

# `document` is the Documentation returned by DocumentationFetcher.fetch(...).
metadata = DocumentMetadata(library_name="python", version="3.13.18")
chunker = DocumentChunker(ChunkingConfig(max_chars=2000, overlap_chars=200))
chunks = chunker.chunk(document, metadata)
```

Supply the canonical library name and actual release from a trusted source manifest.
The chunker does not infer them from URLs, titles or content. Labels such as `latest`,
`stable`, `main`, `master`, `head` and `nightly` are rejected. Other release labels
are accepted without imposing semantic-version syntax. This is metadata preparation,
not proof that a source really belongs to the stated release.

## Boundaries and size accounting

- A heading starts a new section. A level-2 heading inherits the current level-1
  title; siblings replace one another; a new level-1 heading clears deeper levels.
  Skipped levels are accepted without inventing missing parents. Preamble content
  has an empty path. Heading-only sections are retained.
- Existing parsed text and code blocks remain whole when they fit the limit.
  Splitting oversized prose prefers paragraph, newline, sentence and whitespace
  boundaries, in that order. Hard character splits are the final fallback.
- Fitting code blocks are not split just to fill spare space. Oversized code splits
  at line endings; an overlong single line is hard-split only when unavoidable.
  Language hints and exact source characters remain available in `parts`.
- The default hard budget is **2,000 Unicode characters**, including the two-newline
  separators joining parts in `content`. This is explicitly not a token estimate.
  Heading paths are separate metadata and do not consume that content budget.
- Default overlap is at most **200 characters**, including separators between carried
  parts. Only trailing new prose from the immediately preceding chunk is eligible.
  It never crosses a heading boundary, repeats code/headings, or produces an
  overlap-only chunk. If a suffix must be shortened, it begins at a word boundary.
- Overlap can be smaller than requested or absent if it cannot fit with new content.
  Oversized prose reserves up to half the chunk budget for overlap; fitting blocks
  and code are never split merely to force an exact overlap quota.
- Chunk indexes start at zero and are contiguous. Input is never mutated.

`ChunkingConfig` validates `max_chars` (32–64,000), `overlap_chars` (0 up to but
excluding `max_chars`), and `max_chunks` (default 10,000, maximum 100,000). If you
reduce `max_chars` below the default overlap, explicitly reduce `overlap_chars` too.

## Metadata and identity

Every chunk has the following fields:

| Field | Definition |
| --- | --- |
| `chunk_id` | Deterministic SHA-256-derived ID, scoped to document, chunker revision, configuration, index, content and provenance |
| `document_id` | Deterministic ID for library/release, source URL, raw-source hash, parser revision and parsed blocks |
| `library_name`, `version` | Explicit supplied labels, identical across one document's chunks |
| `heading_path` | Immutable tuple of ancestor/current heading titles |
| `source_url` | First new part's explicit anchor, otherwise the current section heading URL or document URL |
| `content_hash` | SHA-256 of the exact UTF-8 `content` string, including overlap and separators |
| `chunk_index` | Zero-based document-local ordinal |
| `content` | Ordered part text joined with two newlines, without added Markdown fences |
| `parts` | Immutable typed fragments with block index, half-open character offsets, original source URL, language and overlap flag |
| `chunker_revision` | Algorithm/output revision, initially `1` |

The fetch timestamp does not affect IDs. Re-fetching the same source with the same
parsed output is deterministic. A parser/content/release change changes the document
ID. Changing chunk configuration changes chunk IDs but not the document ID. Repeated
identical text has the same content hash but different positional chunk IDs. Identical
documents in different versions never share document/chunk IDs.

Use `parts` to reconstruct exact original blocks: ignore overlap parts, then concatenate
their source spans in order. The readable `content` representation deliberately adds
separators between parts, so its hash is distinct from the fetched raw-body hash.
Source offsets refer to parsed blocks, not raw HTML byte offsets.

## Validation and limits

Empty/whitespace-only documents return an empty tuple. Invalid block kinds, heading
levels, Unicode/control characters, source hashes or foreign-document block URLs
raise `MalformedDocument`. Every block URL must match the document URL except for
its fragment. Invalid caller metadata/configuration raises Pydantic `ValidationError`.

Input is capped at 100,000 blocks and 16 Mi characters of block text plus source-URL
and language metadata. Individual headings are capped at 4,096 characters and parser
revision labels at 100 characters to bound repeated metadata processing. Exceeding an
input/output-count limit raises `DocumentTooLarge`; the method returns no partial
result. The implementation is synchronous and does not provide process-level CPU
or memory isolation. Byte, token and grapheme-cluster budgets are not implemented.
Sentence/word boundaries are heuristics, not language-specific linguistic parsing.

The chunker preserves the parser's output; it does not repair boilerplate extraction
or infer missing HTML anchors. No embeddings, search, database persistence, LLM calls,
new HTTP endpoints or frontend integration are included.

## Verification

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -p no:cacheprovider -W error
.\.venv\Scripts\python.exe -m mypy --config-file backend\pyproject.toml
.\.venv\Scripts\python.exe -m ruff check backend scripts
.\.venv\Scripts\python.exe -m ruff format --check backend scripts
```

Strict mypy checking currently covers the two new chunking modules; existing ingestion
modules provide imported types but are not claimed to have full static type coverage.
The normal verification script and CI run this check too. mypy is development-only;
the chunker has no new runtime dependencies.
