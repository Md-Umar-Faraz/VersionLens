# Documentation fetching and parsing

Implemented in `backend/app/ingestion/`. This milestone fetches **one explicitly
approved public URL** and produces an immutable structured document. It does not
crawl links, infer software versions, persist a corpus, chunk text, embed content,
or invoke an LLM. A separate [chunking module](chunking.md) now consumes its output;
the fetcher and fetching CLI do not run chunking automatically.
The frontend and API do not call this service yet.

## Usage

From the repository root, after installing backend dependencies:

```powershell
.\.venv\Scripts\python.exe -m app.ingestion https://docs.python.org/3.13/library/asyncio.html --allow-host docs.python.org
```

This command makes a network request and writes JSON to stdout. Errors go to stderr
with a nonzero exit code. Repeat `--allow-host` only for trusted additional redirect
hosts. No files, database records or model artifacts are created automatically.

From Python (inside an async application):

```python
from app.ingestion import DocumentationFetcher, FetchPolicy

policy = FetchPolicy(allowed_hosts=frozenset({"docs.python.org"}))
document = await DocumentationFetcher(policy).fetch(
    "https://docs.python.org/3.13/library/asyncio.html"
)
for block in document.blocks:
    print(block.kind, block.level, block.language, block.source_url, block.text)
```

The policy must come from trusted configuration, not an unrestricted caller's
request. Allowlisting a host does not bypass public-address restrictions.

## Request policy

- Exact, case-normalized hostname allowlist; no wildcard/subdomain expansion.
- ASCII HTTP/HTTPS URLs only, with standard ports 80/443 for the corresponding
  scheme. Use percent-encoded paths and punycode hostnames where needed.
- Reject credentials, malformed authorities, controls, whitespace, backslashes,
  URLs longer than 8,192 characters, and non-public literal IP addresses.
- Validate every address from the DNS resolver **used by the connector**. No
  separate preflight resolution followed by a potentially different lookup.
  Mixed public/private responses fail closed; DNS caching is disabled.
- Reject loopback, private, link-local, shared, reserved, multicast and mapped or
  common IPv6 transition/translation destinations. Both IPv4 and IPv6 are checked.
- Follow at most three redirects, validating each destination. Reject loops,
  missing locations, disallowed hosts and HTTPS-to-HTTP downgrades.
- Default total network deadline: 30 seconds across redirects and body reads.
  Connection/DNS budget: 5 seconds; socket read inactivity timeout: 10 seconds.
- Maximum body: 2 MiB, checked against advertised length and every streamed chunk.
  Requests ask for identity encoding; compressed responses are rejected and never
  automatically decompressed. This avoids compressed payload expansion.
- TLS certificate/hostname verification stays enabled. Environment proxies and
  netrc credentials are ignored. Cookies are neither stored nor replayed.
- A fetch owns and closes its session/resolver. It follows a single request chain;
  bulk scheduling and application-wide concurrency/rate limits are not implemented.

Use network-level egress restrictions as an additional boundary when deploying
ingestion in an environment with access to internal services. This component is
not exposed as an anonymous URL-fetching API.

## Supported documents and output

Accepted MIME types: `text/html`, `text/markdown`, and `text/x-markdown`.
`text/plain` is accepted only when the final URL path ends in `.md` or `.markdown`.
Missing MIME types and other formats (including PDFs) are rejected. Charset comes
from the HTTP header, with UTF-8/BOM handling as the default. Invalid encodings and
binary control characters fail explicitly; HTML meta-charset sniffing is not implemented.

HTML is parsed with Beautiful Soup's standard-library HTML parser. Prefer `main`,
then `article`, then body/document content. Remove scripts, styles, navigation and
other common boilerplate. Preserve ordered heading levels, text and preformatted
code. HTML IDs become source fragments, and `language-*` code classes are retained.
This is structural extraction, not a browser renderer or site-specific readability engine.

Markdown uses CommonMark tokens, including ATX/setext headings, fenced and indented
code, and language hints. Inline Markdown syntax remains in text blocks. Raw HTML
is not rendered or executed. No GitHub-specific heading anchors are invented.
Unclosed Markdown fences are valid CommonMark and retain their code content;
recoverable broken HTML is tolerated. Empty/unusable documents are rejected.

Output fields:

| Field | Meaning |
| --- | --- |
| `requested_url` | Canonical initial URL, without a fragment |
| `source_url` | Canonical final URL after approved redirects |
| `title` | HTML title or first Markdown H1, when available |
| `content_type` | Accepted response MIME type |
| `content_sha256` | SHA-256 of received identity-encoded body bytes |
| `fetched_at` | Timezone-aware UTC fetch timestamp |
| `parser_revision` | Extraction contract revision, initially `1` |
| `blocks` | Ordered heading/text/code records with source URLs, level/language as applicable |

Code whitespace is retained. Extracted text remains **untrusted source data**;
downstream consumers must not execute it or insert it into HTML without escaping.
This result does not prove release identity. A later manifest must explicitly bind
it to a library/release/revision before it can become a retrievable corpus.

## Errors and tests

Catch `IngestionError` for the public failure boundary, or its specific subclasses:
`InvalidURL` / `UnsafeAddress`, `FetchError` / `FetchTimeout`, `DocumentTooLarge`,
`UnsupportedContentType`, and `MalformedDocument`. Error messages avoid response
bodies and URL credentials; exception causes retain diagnostic context. Task
cancellation propagates rather than being converted into a network failure.

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests\test_ingestion.py -p no:cacheprovider -W error
```

Tests use fake responses and controlled DNS/socket boundaries, not external
websites. They cover successful parsing, provenance, recovery, URL restrictions,
DNS/public-IP enforcement, revalidation between fetches, redirects, HTTP/network
errors, timeouts, cancellation, MIME/encoding validation, size limits and CLI output.

Dependencies: aiohttp for connector-level DNS controls and bounded async streaming;
Beautiful Soup for tolerant HTML; markdown-it-py for CommonMark parsing. These were
resolved as Python 3.13 Windows wheels, installed only in `.venv`, and pinned with
their transitive dependencies in the existing development lock.
