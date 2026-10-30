"""Fetch one allowlisted document. No crawling, persistence or model execution."""

import asyncio
import hashlib
from datetime import UTC, datetime
from email.message import Message
from urllib.parse import urljoin, urlsplit

import aiohttp

from app.ingestion.errors import (
    DocumentTooLarge,
    FetchError,
    FetchTimeout,
    InvalidURL,
    MalformedDocument,
    UnsupportedContentType,
)
from app.ingestion.models import Documentation
from app.ingestion.parsers import parse_html, parse_markdown
from app.ingestion.safety import FetchPolicy, PublicResolver, validate_url

REDIRECTS = {301, 302, 303, 307, 308}


class DocumentationFetcher:
    def __init__(self, policy: FetchPolicy):
        self.policy = policy

    async def fetch(self, url: str) -> Documentation:
        requested_url = validate_url(url, self.policy)
        try:
            # One deadline includes DNS, redirects, headers and streamed body reads.
            async with asyncio.timeout(self.policy.total_timeout):
                resolver = PublicResolver()
                try:
                    connector = aiohttp.TCPConnector(
                        resolver=resolver, use_dns_cache=False, limit=1, force_close=True
                    )
                    async with aiohttp.ClientSession(
                        connector=connector,
                        trust_env=False,
                        cookie_jar=aiohttp.DummyCookieJar(),
                        auto_decompress=False,
                        timeout=aiohttp.ClientTimeout(
                            total=self.policy.total_timeout,
                            connect=self.policy.connect_timeout,
                            sock_read=self.policy.read_timeout,
                        ),
                        headers={
                            "User-Agent": "VersionLens/0.1 documentation-ingestion",
                            "Accept": "text/html, text/markdown, text/plain;q=0.8",
                            "Accept-Encoding": "identity",
                        },
                    ) as session:
                        return await self._fetch(session, requested_url)
                finally:
                    await resolver.close()
        except TimeoutError as error:
            raise FetchTimeout("Documentation request timed out") from error
        except aiohttp.ClientError as error:
            raise FetchError(
                "Documentation request failed at the network or protocol layer"
            ) from error

    async def _fetch(self, session: aiohttp.ClientSession, requested_url: str) -> Documentation:
        current = requested_url
        visited: set[str] = set()
        for hop in range(self.policy.max_redirects + 1):
            if current in visited:
                raise FetchError("Redirect loop detected")
            visited.add(current)
            async with session.get(current, allow_redirects=False) as response:
                if response.status in REDIRECTS:
                    location = response.headers.get("Location")
                    if not location or hop == self.policy.max_redirects:
                        raise FetchError("Missing redirect location or redirect limit exceeded")
                    # Reject control characters before urljoin/urlsplit can discard them.
                    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in location):
                        raise InvalidURL("Invalid redirect location")
                    try:
                        destination = validate_url(urljoin(current, location), self.policy)
                    except ValueError as error:
                        raise InvalidURL("Invalid redirect authority") from error
                    if current.startswith("https:") and destination.startswith("http:"):
                        raise InvalidURL("HTTPS downgrades are not allowed")
                    current = destination
                    continue
                if response.status != 200:
                    raise FetchError(f"Documentation server returned HTTP {response.status}")
                media = Message()
                media["Content-Type"] = response.headers.get("Content-Type", "")
                # Message.get_content_type() silently turns invalid MIME syntax into
                # text/plain, which must not authorize an otherwise unsupported response.
                content_type = (
                    response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
                )
                markdown = content_type in {"text/markdown", "text/x-markdown"}
                if content_type == "text/plain":
                    markdown = urlsplit(current).path.lower().endswith((".md", ".markdown"))
                if not response.headers.get("Content-Type") or (
                    content_type != "text/html" and not markdown
                ):
                    raise UnsupportedContentType("Expected HTML or Markdown documentation")
                if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                    raise UnsupportedContentType("Compressed responses are not supported")
                length = response.content_length
                if length is not None and length > self.policy.max_bytes:
                    raise DocumentTooLarge("Document exceeds the response byte limit")
                body = bytearray()
                async for chunk in response.content.iter_chunked(16384):
                    if len(body) + len(chunk) > self.policy.max_bytes:
                        raise DocumentTooLarge("Document exceeds the response byte limit")
                    body.extend(chunk)
                try:
                    text = body.decode(media.get_content_charset() or "utf-8-sig", errors="strict")
                except (LookupError, UnicodeError) as error:
                    raise MalformedDocument("Document uses an invalid encoding") from error
                if any(ord(c) < 32 and c not in "\n\r\t" for c in text):
                    raise MalformedDocument("Document contains binary control characters")
                parser = parse_markdown if markdown else parse_html
                title, blocks = parser(text, current)
                return Documentation(
                    requested_url=requested_url,
                    source_url=current,
                    title=title,
                    content_type=content_type,
                    content_sha256=hashlib.sha256(body).hexdigest(),
                    fetched_at=datetime.now(UTC),
                    blocks=blocks,
                )
        raise FetchError("Redirect limit exceeded")
