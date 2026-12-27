import asyncio
import hashlib
import socket
import ssl
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest
from aiohttp.resolver import ThreadedResolver

from app.ingestion import DocumentationFetcher, FetchPolicy
from app.ingestion.errors import (
    DocumentTooLarge,
    FetchError,
    FetchTimeout,
    InvalidURL,
    MalformedDocument,
    UnsafeAddress,
    UnsupportedContentType,
)
from app.ingestion.parsers import parse_html, parse_markdown
from app.ingestion.safety import PublicResolver, public_address, validate_url

pytestmark = pytest.mark.anyio
URL = "https://docs.example/v1/guide"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def policy():
    return FetchPolicy(allowed_hosts=frozenset({"docs.example"}))


class Response:
    def __init__(self, body=b"<h1>Guide</h1>", *, status=200, headers=None, delay=0):
        self.body = body
        self.status = status
        self.headers = {"Content-Type": "text/html"} if headers is None else headers
        self.content_length = (
            int(self.headers["Content-Length"]) if "Content-Length" in self.headers else None
        )
        self.content = self
        self.delay = delay
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        self.closed = True

    async def iter_chunked(self, size):
        if self.delay:
            await asyncio.sleep(self.delay)
        for start in range(0, len(self.body), min(size, 7)):
            yield self.body[start : start + min(size, 7)]


@pytest.fixture
def serve(monkeypatch):
    calls = []

    def install(*responses):
        queue = iter(responses)

        def get(session, url, *, allow_redirects):
            assert allow_redirects is False
            assert session.trust_env is False
            assert session.headers["Accept-Encoding"] == "identity"
            assert isinstance(session.cookie_jar, aiohttp.DummyCookieJar)
            calls.append(url)
            response = next(queue)
            if isinstance(response, Exception):
                raise response
            return response

        monkeypatch.setattr(aiohttp.ClientSession, "get", get)
        return calls

    return install


async def test_html_ingestion_preserves_structure_and_provenance(policy, serve):
    body = b"""<html><title>Guide</title><nav>Ignore me</nav><main>
    <h1 id="intro">Introduction</h1><p>Use <code>client()</code>.</p>
    <pre><code class="language-python">if True:\n    run()\n</code></pre>
    <h2 id="next">Next</h2><script>alert(1)</script></main></html>"""
    response = Response(body)
    serve(response)
    doc = await DocumentationFetcher(policy).fetch(URL + "#intro")
    assert doc.requested_url == doc.source_url == URL
    assert doc.title == "Guide"
    assert doc.content_sha256 == hashlib.sha256(body).hexdigest()
    assert doc.fetched_at.utcoffset().total_seconds() == 0
    assert [block.kind for block in doc.blocks] == ["heading", "text", "code", "heading"]
    assert doc.blocks[0].level == 1
    assert doc.blocks[0].source_url == URL + "#intro"
    assert doc.blocks[2].text == "if True:\n    run()\n"
    assert doc.blocks[2].language == "python"
    assert doc.blocks[3].level == 2
    assert response.closed


@pytest.mark.parametrize("content_type", ["text/markdown", "text/x-markdown", "text/plain"])
async def test_markdown_ingestion(policy, serve, content_type):
    body = b"# Guide\n\nText with `inline()` code.\n\n## Example\n\n```python\nx = 1\n```\n"
    serve(Response(body, headers={"Content-Type": content_type}))
    doc = await DocumentationFetcher(policy).fetch(URL + ".md")
    assert doc.title == "Guide"
    assert [b.kind for b in doc.blocks] == ["heading", "text", "heading", "code"]
    assert doc.blocks[-1].text == "x = 1\n"
    assert doc.blocks[-1].language == "python"
    assert all(b.source_url == URL + ".md" for b in doc.blocks)


@pytest.mark.parametrize(
    "url",
    [
        "",
        "ftp://docs.example/file",
        "file:///etc/passwd",
        "//docs.example/file",
        "https://user:pass@docs.example/",
        "https://docs.example:8080/",
        "https://docs.example:/",
        "https://docs.example.evil.test/",
        "https://docs.example./",
        "https://docs.example\\@evil.test/",
        " https://docs.example/",
        "https://docs.exa\nmple/",
        "https://[::1]/",
        "https://127.0.0.1/",
        "https://169.254.169.254/latest/meta-data/",
        "https://[invalid/",
        "https://docs.example:bad/",
        "https://docs.example/%" + "a" * 8200,
    ],
)
async def test_invalid_urls_never_issue_requests(policy, serve, url):
    calls = serve()
    with pytest.raises(InvalidURL):
        await DocumentationFetcher(policy).fetch(url)
    assert calls == []


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Content-Type": "application/json"},
        {"Content-Type": "image/png"},
        {"Content-Type": "text/plain"},
        {"Content-Type": "text/html", "Content-Encoding": "gzip"},
    ],
)
async def test_unsupported_responses(policy, serve, headers):
    serve(Response(headers=headers))
    with pytest.raises(UnsupportedContentType):
        await DocumentationFetcher(policy).fetch(URL)


@pytest.mark.parametrize(
    "error,expected",
    [
        (aiohttp.ClientConnectionError("network detail"), FetchError),
        (aiohttp.ClientPayloadError("truncated"), FetchError),
        (aiohttp.ClientSSLError(None, OSError("TLS failure")), FetchError),
        (TimeoutError("timeout"), FetchTimeout),
    ],
)
async def test_network_failures_are_typed(policy, serve, error, expected):
    serve(error)
    with pytest.raises(expected):
        await DocumentationFetcher(policy).fetch(URL)


@pytest.mark.parametrize("status", [204, 206, 400, 403, 404, 429, 500])
async def test_http_errors(policy, serve, status):
    serve(Response(status=status))
    with pytest.raises(FetchError, match=f"HTTP {status}"):
        await DocumentationFetcher(policy).fetch(URL)


async def test_redirect_preserves_requested_and_final_urls(policy, serve):
    calls = serve(Response(status=302, headers={"Location": "/v1/final"}), Response())
    doc = await DocumentationFetcher(policy).fetch(URL)
    assert doc.requested_url == URL
    assert doc.source_url == "https://docs.example/v1/final"
    assert doc.blocks[0].source_url == doc.source_url
    assert calls == [URL, doc.source_url]


@pytest.mark.parametrize(
    "location",
    [
        "http://docs.example/insecure",
        "https://evil.test/",
        "http://127.0.0.1/",
        "https://user:password@docs.example/",
        "\nhttps://docs.example/",
    ],
)
async def test_unsafe_redirect_is_blocked_before_second_request(policy, serve, location):
    calls = serve(Response(status=302, headers={"Location": location}))
    with pytest.raises(InvalidURL):
        await DocumentationFetcher(policy).fetch(URL)
    assert calls == [URL]


async def test_redirect_loop_and_missing_location(policy, serve):
    for headers in ({"Location": URL}, {}):
        serve(Response(status=302, headers=headers))
        with pytest.raises(FetchError):
            await DocumentationFetcher(policy).fetch(URL)


async def test_redirect_limit(policy, serve):
    calls = serve(Response(status=302, headers={"Location": "/next"}))
    with pytest.raises(FetchError):
        await DocumentationFetcher(policy.model_copy(update={"max_redirects": 0})).fetch(URL)
    assert calls == [URL]


@pytest.mark.parametrize("advertised", [True, False])
async def test_document_size_limit(policy, serve, advertised):
    headers = {"Content-Type": "text/html"}
    if advertised:
        headers["Content-Length"] = "1000"
    response = Response(b"x" * 1000, headers=headers)
    serve(response)
    with pytest.raises(DocumentTooLarge):
        await DocumentationFetcher(policy.model_copy(update={"max_bytes": 32})).fetch(URL)
    assert response.closed


async def test_total_deadline_stops_slow_body(policy, serve):
    response = Response(delay=1)
    serve(response)
    with pytest.raises(FetchTimeout):
        await DocumentationFetcher(policy.model_copy(update={"total_timeout": 0.01})).fetch(URL)
    assert response.closed


@pytest.mark.parametrize(
    "body,content_type",
    [
        (b"", "text/html"),
        (b" \n", "text/markdown"),
        (b"<script>ignored()</script>", "text/html"),
        (b"\xff\xfe\xff", "text/html"),
        (b"Hello\x00world", "text/markdown"),
        (b"Hello", "text/html; charset=not-a-codec"),
    ],
)
async def test_malformed_documents(policy, serve, body, content_type):
    serve(Response(body, headers={"Content-Type": content_type}))
    with pytest.raises(MalformedDocument):
        await DocumentationFetcher(policy).fetch(URL)


def test_recoverable_html_and_markdown_are_preserved():
    _, blocks = parse_html("<main><h1>Guide</h1><pre><code>  x()", URL)
    assert blocks[-1].text == "  x()"
    title, blocks = parse_markdown("Guide\n=====\n\n```python\n  x()", URL)
    assert title == "Guide"
    assert blocks[-1].text == "  x()"
    assert blocks[-1].language == "python"


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "100.64.0.1",
        "0.0.0.0",
        "224.0.0.1",
        "::1",
        "fe80::1",
        "fc00::1",
        "::ffff:127.0.0.1",
        "ff02::1",
        "not-an-address",
    ],
)
def test_non_public_addresses_are_rejected(address):
    with pytest.raises(UnsafeAddress):
        public_address(address)


def dns_record(address):
    return {
        "hostname": "docs.example",
        "host": address,
        "port": 443,
        "family": socket.AF_INET,
        "proto": socket.IPPROTO_TCP,
        "flags": socket.AI_NUMERICHOST | socket.AI_NUMERICSERV,
    }


async def test_mixed_dns_answer_fails_closed(monkeypatch):
    monkeypatch.setattr(
        ThreadedResolver,
        "resolve",
        AsyncMock(return_value=[dns_record("93.184.216.34"), dns_record("127.0.0.1")]),
    )
    resolver = PublicResolver()
    try:
        with pytest.raises(UnsafeAddress):
            await resolver.resolve("docs.example", 443)
    finally:
        await resolver.close()


@pytest.mark.parametrize(
    "address,expected", [("93.184.216.34", FetchError), ("127.0.0.1", UnsafeAddress)]
)
async def test_real_connector_uses_only_validated_dns_addresses(
    policy, monkeypatch, address, expected
):
    # Exercise the actual connector, but stop before opening any socket.
    resolve = AsyncMock(return_value=[dns_record(address)])
    monkeypatch.setattr(ThreadedResolver, "resolve", resolve)
    destinations = []

    async def stop_before_socket(*args, **kwargs):
        destinations.extend(info[4][0] for info in kwargs["addr_infos"])
        raise OSError("No network access in tests")

    monkeypatch.setattr("aiohttp.connector.aiohappyeyeballs.start_connection", stop_before_socket)
    with pytest.raises(expected):
        await DocumentationFetcher(policy).fetch(URL)
    assert destinations == ([address] if address == "93.184.216.34" else [])
    assert resolve.await_count == 1


async def test_dns_failure_is_fetch_error(policy, monkeypatch):
    monkeypatch.setattr(ThreadedResolver, "resolve", AsyncMock(side_effect=socket.gaierror("DNS")))
    with pytest.raises(FetchError):
        await DocumentationFetcher(policy).fetch(URL)


def test_url_canonicalization(policy):
    assert validate_url("https://DOCS.EXAMPLE:443/v1?q=abc#anchor", policy) == URL.replace(
        "/guide", "?q=abc"
    )


def test_html_header_heading_and_code_line_breaks_survive():
    title, blocks = parse_html(
        "<html><head><title>Page</title></head><body><article><header><h1>Heading</h1>"
        "</header><pre><code>first<br>  second</code></pre></article></body></html>",
        URL,
    )
    assert title == "Page"
    assert [block.kind for block in blocks] == ["heading", "code"]
    assert blocks[-1].text == "first\n  second"


@pytest.mark.parametrize("address", ["64:ff9b::7f00:1", "64:ff9b:1::a00:1", "2002:7f00:1::"])
def test_ipv6_translation_addresses_rejected(address):
    with pytest.raises(UnsafeAddress):
        public_address(address)


async def test_cancellation_propagates_and_closes_response(policy, serve):
    response = Response(delay=10)
    calls = serve(response)
    task = asyncio.create_task(DocumentationFetcher(policy).fetch(URL))
    while not calls:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert response.closed


async def test_dns_is_revalidated_on_later_fetch(policy, monkeypatch):
    resolve = AsyncMock(side_effect=[[dns_record("93.184.216.34")], [dns_record("127.0.0.1")]])
    monkeypatch.setattr(ThreadedResolver, "resolve", resolve)
    connect = AsyncMock(side_effect=OSError("Socket disabled for test"))
    monkeypatch.setattr("aiohttp.connector.aiohappyeyeballs.start_connection", connect)
    fetcher = DocumentationFetcher(policy)
    with pytest.raises(FetchError):
        await fetcher.fetch(URL)
    with pytest.raises(UnsafeAddress):
        await fetcher.fetch(URL)
    assert resolve.await_count == 2
    assert connect.await_count == 1


async def test_empty_dns_answers_fail_closed(monkeypatch):
    monkeypatch.setattr(ThreadedResolver, "resolve", AsyncMock(return_value=[]))
    resolver = PublicResolver()
    try:
        with pytest.raises(UnsafeAddress):
            await resolver.resolve("docs.example", 443)
    finally:
        await resolver.close()


def test_cli_produces_structured_json(monkeypatch, capsys):
    import json
    from datetime import UTC, datetime

    from app.ingestion.__main__ import main
    from app.ingestion.models import Documentation, DocumentBlock

    document = Documentation(
        URL,
        URL,
        "Guide",
        "text/html",
        "hash",
        datetime.now(UTC),
        (DocumentBlock("heading", "Guide", URL, level=1),),
    )
    monkeypatch.setattr(DocumentationFetcher, "fetch", AsyncMock(return_value=document))
    assert main([URL, "--allow-host", "docs.example"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["source_url"] == URL
    assert result["blocks"][0]["text"] == "Guide"


def test_cli_error_has_no_url_or_traceback(capsys):
    from app.ingestion.__main__ import main

    assert main(["https://user:secret@docs.example", "--allow-host", "docs.example"]) == 1
    result = capsys.readouterr()
    assert result.out == ""
    assert "InvalidURL" in result.err
    assert "secret" not in result.err
    assert "Traceback" not in result.err


@pytest.mark.parametrize("address", ["fec0::1", "feff:ffff::1"])
def test_deprecated_ipv6_site_local_is_not_public(address, policy):
    with pytest.raises(UnsafeAddress):
        public_address(address)
    with pytest.raises(UnsafeAddress):
        FetchPolicy(allowed_hosts=frozenset({address}))
    with pytest.raises(UnsafeAddress):
        validate_url(f"https://[{address}]/", policy)


@pytest.mark.parametrize("location", ["https://[broken/", "https://[::1", "//[broken/"])
async def test_malformed_redirect_authority_is_typed_and_closed(policy, serve, location):
    response = Response(status=302, headers={"Location": location})
    calls = serve(response)
    with pytest.raises(InvalidURL):
        await DocumentationFetcher(policy).fetch(URL)
    assert response.closed
    assert calls == [URL]


@pytest.mark.parametrize("mime", ["garbage", "application", "text/html, application/json"])
async def test_invalid_mime_cannot_fall_back_to_plain_markdown(policy, serve, mime):
    serve(Response(b"# Untrusted", headers={"Content-Type": mime}))
    with pytest.raises(UnsupportedContentType):
        await DocumentationFetcher(policy).fetch(URL + ".md")


@pytest.mark.parametrize("private", ["127.0.0.1", "fec0::1", "::ffff:8.8.8.8"])
@pytest.mark.parametrize("reverse", [False, True])
async def test_mixed_dns_never_reaches_socket(policy, monkeypatch, private, reverse):
    records = [dns_record("93.184.216.34"), dns_record(private)]
    records[1]["family"] = socket.AF_INET6 if ":" in private else socket.AF_INET
    if reverse:
        records.reverse()
    monkeypatch.setattr(ThreadedResolver, "resolve", AsyncMock(return_value=records))
    connect = AsyncMock(side_effect=AssertionError("Unsafe socket attempt"))
    monkeypatch.setattr("aiohttp.connector.aiohappyeyeballs.start_connection", connect)
    with pytest.raises(UnsafeAddress):
        await DocumentationFetcher(policy).fetch(URL)
    connect.assert_not_awaited()


@pytest.mark.parametrize("same_host", [False, True])
async def test_redirect_dns_is_checked_before_connecting(policy, monkeypatch, same_host):
    # Only the first response is synthetic; the redirect uses the actual request
    # and connector stack, including PublicResolver.
    target = "docs.example" if same_host else "cdn.example"
    policy = FetchPolicy(allowed_hosts=frozenset({"docs.example", "cdn.example"}))
    original_get = aiohttp.ClientSession.get
    first = Response(status=302, headers={"Location": f"https://{target}/other"})

    def get(session, url, **kwargs):
        if url == URL:
            return first
        return original_get(session, url, **kwargs)

    monkeypatch.setattr(aiohttp.ClientSession, "get", get)
    resolve = AsyncMock(return_value=[dns_record("169.254.169.254")])
    monkeypatch.setattr(ThreadedResolver, "resolve", resolve)
    connect = AsyncMock(side_effect=AssertionError("Unsafe socket attempt"))
    monkeypatch.setattr("aiohttp.connector.aiohappyeyeballs.start_connection", connect)
    with pytest.raises(UnsafeAddress):
        await DocumentationFetcher(policy).fetch(URL)
    assert resolve.await_args.args[0] == target
    assert first.closed
    connect.assert_not_awaited()


@pytest.mark.parametrize("address", ["93.184.216.34", "2606:4700:4700::1111"])
async def test_public_literal_uses_checked_ip_without_dns(monkeypatch, address):
    policy = FetchPolicy(allowed_hosts=frozenset({address}))
    authority = f"[{address}]" if ":" in address else address
    resolve = AsyncMock(side_effect=AssertionError("Literal must not require DNS"))
    monkeypatch.setattr(ThreadedResolver, "resolve", resolve)
    destinations = []

    async def stop_before_socket(*args, **kwargs):
        # aiohttp mutates the address list after a failed attempt; snapshot it here.
        destinations.extend(info[4][0] for info in kwargs["addr_infos"])
        raise OSError("Test stops before connecting")

    connect = AsyncMock(side_effect=stop_before_socket)
    monkeypatch.setattr("aiohttp.connector.aiohappyeyeballs.start_connection", connect)
    with pytest.raises(FetchError):
        await DocumentationFetcher(policy).fetch(f"https://{authority}/")
    assert destinations == [address]
    resolve.assert_not_awaited()


@pytest.mark.parametrize(
    "address",
    [
        "0.0.0.0",
        "127.0.0.1",
        "10.1.2.3",
        "172.31.255.255",
        "192.168.0.1",
        "169.254.169.254",
        "240.0.0.1",
        "::1",
        "fe80::1",
        "fc00::1",
        "::ffff:93.184.216.34",
        "fec0::1",
    ],
)
def test_literal_restriction_is_not_just_allowlist_mismatch(policy, address):
    authority = f"[{address}]" if ":" in address else address
    with pytest.raises(UnsafeAddress):
        validate_url(f"https://{authority}/", policy)


@pytest.mark.parametrize(
    "url",
    [
        "https://docs.example@evil.test/",
        "https://docs.example%2eevil.test/",
        "https://sub.docs.example/",
        "https://docs.example:443.evil.test/",
        "https://docs.example%00.evil.test/",
        "https://[::ffff:127.0.0.1]/",
    ],
)
def test_allowlist_and_authority_ambiguities(policy, url):
    with pytest.raises(InvalidURL):
        validate_url(url, policy)


async def test_tls_context_verifies_certificates_and_original_hostname(policy, monkeypatch):
    monkeypatch.setattr(
        ThreadedResolver, "resolve", AsyncMock(return_value=[dns_record("93.184.216.34")])
    )
    sock = Mock(spec=socket.socket)
    monkeypatch.setattr(
        "aiohttp.connector.aiohappyeyeballs.start_connection", AsyncMock(return_value=sock)
    )
    attempts = []

    async def reject_untrusted_certificate(*args, **kwargs):
        attempts.append(kwargs)
        assert kwargs["ssl"].verify_mode == ssl.CERT_REQUIRED
        assert kwargs["ssl"].check_hostname is True
        assert kwargs["server_hostname"] == "docs.example"
        raise ssl.SSLCertVerificationError("Untrusted certificate in test")

    monkeypatch.setattr(
        asyncio.get_running_loop(), "create_connection", reject_untrusted_certificate
    )
    with pytest.raises(FetchError) as captured:
        await DocumentationFetcher(policy).fetch(URL)
    assert isinstance(captured.value.__cause__, aiohttp.ClientConnectorCertificateError)
    assert len(attempts) == 1  # No retry using an insecure SSL context.


async def test_session_security_settings_and_phase_timeouts(policy, monkeypatch):
    seen = False

    def get(session, url, **kwargs):
        nonlocal seen
        seen = True
        assert session.auto_decompress is False
        assert session.trust_env is False
        assert session.timeout.connect == policy.connect_timeout
        assert session.timeout.sock_read == policy.read_timeout
        assert session.timeout.total == policy.total_timeout
        assert kwargs == {"allow_redirects": False}
        assert "Authorization" not in session.headers
        assert "Cookie" not in session.headers
        return Response()

    monkeypatch.setattr(aiohttp.ClientSession, "get", get)
    await DocumentationFetcher(policy).fetch(URL)
    assert seen


async def test_total_timeout_includes_dns(policy, monkeypatch):
    started = asyncio.Event()

    async def unresolved(*args, **kwargs):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(ThreadedResolver, "resolve", unresolved)
    with pytest.raises(FetchTimeout):
        await DocumentationFetcher(policy.model_copy(update={"total_timeout": 0.02})).fetch(URL)
    assert started.is_set()


async def test_truncated_stream_is_typed_and_closed(policy, serve):
    class Truncated(Response):
        async def iter_chunked(self, size):
            yield b"<h1>partial"
            raise aiohttp.ClientPayloadError("Truncated body")

    response = Truncated()
    serve(response)
    with pytest.raises(FetchError):
        await DocumentationFetcher(policy).fetch(URL)
    assert response.closed


async def test_stream_limit_cannot_be_bypassed_by_small_advertised_length(policy, serve):
    response = Response(b"x" * 65, headers={"Content-Type": "text/html", "Content-Length": "1"})
    serve(response)
    with pytest.raises(DocumentTooLarge):
        await DocumentationFetcher(policy.model_copy(update={"max_bytes": 64})).fetch(URL)
    assert response.closed


async def test_total_deadline_is_not_reset_for_redirects(policy, serve):
    class SlowRedirect(Response):
        async def __aenter__(self):
            await asyncio.sleep(0.02)
            return self

    calls = serve(
        SlowRedirect(status=302, headers={"Location": "/second"}),
        SlowRedirect(status=302, headers={"Location": "/third"}),
        Response(),
    )
    with pytest.raises(FetchTimeout):
        await DocumentationFetcher(policy.model_copy(update={"total_timeout": 0.03})).fetch(URL)
    assert len(calls) <= 2


def test_html_parser_preserves_identifiers_signatures_entities_and_code_blocks():
    html = """<html><head><title>asyncio &mdash; Python  3.13</title></head><body><main>
    <h1 id="tasks">Creating Tasks</h1>
    <dl class="py function">
      <dt class="sig" id="asyncio.create_task">
        <span class="sig-prename">asyncio.</span><span
        class="sig-name">create_task</span>(<em>coro</em>, *, <em>name=None</em>)
      </dt>
      <dd>
        <p>Wrap the <em>coro</em> coroutine &amp; schedule <code>asyncio.TaskGroup()</code>.<br>
        Returns a <code>Task</code> object.</p>
        <pre><code class="language-python">async def main():
    tg = asyncio.TaskGroup()
    t = asyncio.create_task(work())
</code></pre>
      </dd>
    </dl>
    <ul><li>Use <code>gather()</code> for multiple &lt;tasks&gt;.</li></ul>
    </main></body></html>"""
    title, blocks = parse_html(html, URL)
    assert title == "asyncio \u2014 Python 3.13"
    assert [b.kind for b in blocks] == ["heading", "text", "text", "code", "text"]
    assert blocks[0].source_url == URL + "#tasks"
    assert blocks[1].text == "asyncio.create_task(coro, *, name=None)"
    assert blocks[1].source_url == URL + "#asyncio.create_task"
    assert (
        blocks[2].text
        == "Wrap the coro coroutine & schedule asyncio.TaskGroup(). Returns a Task object."
    )
    assert (
        blocks[3].text
        == "async def main():\n    tg = asyncio.TaskGroup()\n    t = asyncio.create_task(work())\n"
    )
    assert blocks[3].language == "python"
    assert blocks[4].text == "Use gather() for multiple <tasks>."


def test_html_parser_preserves_nested_paragraph_boundaries_inside_definitions():
    html = """<main><dl><dt id="fn"><code>fn(a, b=1)</code></dt><dd>
    <p>First paragraph sentence.</p>
    <p>Second paragraph sentence.</p>
    </dd></dl></main>"""
    _, blocks = parse_html(html, URL)
    assert [b.text for b in blocks] == [
        "fn(a, b=1)",
        "First paragraph sentence.",
        "Second paragraph sentence.",
    ]
    assert blocks[0].source_url == URL + "#fn"
