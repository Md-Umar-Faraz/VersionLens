"""Deterministic structure-aware chunking. No network, model or storage operations."""

import hashlib
import json
import re
from collections.abc import Iterator
from dataclasses import asdict, replace
from urllib.parse import urldefrag, urlsplit

from app.ingestion.chunk_models import ChunkingConfig, ChunkPart, DocumentChunk, DocumentMetadata
from app.ingestion.errors import DocumentTooLarge, MalformedDocument
from app.ingestion.models import Documentation, DocumentBlock

CHUNKER_REVISION = "1"
MAX_INPUT_CHARS = 16 * 1024 * 1024
MAX_BLOCKS = 100_000
MAX_HEADING_CHARS = 4096
SEPARATOR = "\n\n"


def _digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _valid_string(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        value.encode("utf-8")
    except UnicodeError:
        return False
    return not any(ord(c) < 32 and c not in "\t\r\n" or ord(c) == 127 for c in value)


def _validate_document(document: Documentation) -> None:
    if not isinstance(document, Documentation) or not isinstance(document.blocks, tuple):
        raise MalformedDocument("Expected an immutable parsed Documentation record")
    if len(document.blocks) > MAX_BLOCKS:
        raise DocumentTooLarge("Document exceeds the chunking block limit")
    if (
        not isinstance(document.content_sha256, str)
        or not re.fullmatch(r"[0-9a-f]{64}", document.content_sha256)
        or not _valid_string(document.parser_revision)
        or not document.parser_revision.strip()
        or len(document.parser_revision) > 100
    ):
        raise MalformedDocument("Document hash or parser revision is invalid")
    try:
        if not _valid_string(document.source_url) or len(document.source_url) > 8192:
            raise ValueError
        url = urlsplit(document.source_url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.fragment
            or any(c.isspace() for c in document.source_url)
            or "\\" in document.source_url
        ):
            raise ValueError
        _ = url.port
    except ValueError as error:
        raise MalformedDocument("Document source URL is invalid") from error
    total = 0
    for block in document.blocks:
        if (
            not isinstance(block, DocumentBlock)
            or not isinstance(block.kind, str)
            or block.kind not in {"heading", "text", "code"}
        ):
            raise MalformedDocument("Invalid parsed block kind")
        if not _valid_string(block.text):
            raise MalformedDocument("Block text must be valid Unicode without binary controls")
        total += len(block.text)
        if total > MAX_INPUT_CHARS:
            raise DocumentTooLarge("Document exceeds the chunking character limit")
        try:
            if (
                not _valid_string(block.source_url)
                or len(block.source_url) > 8192
                or any(c.isspace() for c in block.source_url)
                or urldefrag(block.source_url)[0] != document.source_url
            ):
                raise ValueError
        except ValueError as error:
            raise MalformedDocument("Block source URL does not belong to this document") from error
        if block.kind == "heading":
            if type(block.level) is not int or not 1 <= block.level <= 6 or not block.text.strip():
                raise MalformedDocument("Heading requires nonempty text and a level from 1 to 6")
            if len(block.text) > MAX_HEADING_CHARS:
                raise DocumentTooLarge("Heading exceeds the metadata character limit")
        elif block.level is not None:
            raise MalformedDocument("Only heading blocks may have a heading level")
        if block.language is not None and (
            block.kind != "code" or not _valid_string(block.language) or len(block.language) > 200
        ):
            raise MalformedDocument("Invalid code language metadata")
        total += len(block.source_url) + len(block.language or "")
        if total > MAX_INPUT_CHARS:
            raise DocumentTooLarge("Document exceeds the chunking character limit")


def _ranges(text: str, limit: int, code: bool) -> Iterator[tuple[int, int]]:
    """Preserve every character; prefer natural boundaries before hard splitting."""
    start = 0
    while start < len(text):
        end = min(start + limit, len(text))
        if end < len(text):
            window = text[start:end]
            if code:
                boundary = window.rfind("\n") + 1
            else:
                boundary = 0
                for pattern in (r"\n\s*\n", r"\n", r"[.!?](?:[\"')\]]*)\s+", r"\s+"):
                    matches = list(re.finditer(pattern, window))
                    if matches:
                        boundary = matches[-1].end()
                        break
            if boundary:
                end = start + boundary
        yield start, end
        start = end


def _overlap(parts: list[ChunkPart], budget: int) -> list[ChunkPart]:
    """Only carry a trailing run of new prose; never carry headings or code."""
    result: list[ChunkPart] = []
    for part in reversed(parts):
        if part.kind != "text" or part.is_overlap or budget <= 0:
            break
        available = budget - (len(SEPARATOR) if result else 0)
        if available <= 0:
            break
        start = max(0, len(part.text) - available)
        if start:
            boundary = re.search(r"\s+", part.text[start:])
            if boundary is None:
                break
            start += boundary.end()
        text = part.text[start:]
        if not text.strip():
            break
        result.insert(
            0, replace(part, text=text, start_char=part.start_char + start, is_overlap=True)
        )
        budget -= len(text) + (len(SEPARATOR) if len(result) > 1 else 0)
        if start:
            break
    return result


def _pack(parts: Iterator[ChunkPart], config: ChunkingConfig) -> Iterator[tuple[ChunkPart, ...]]:
    current: list[ChunkPart] = []
    size = 0
    for part in parts:
        extra = len(part.text) + (len(SEPARATOR) if current else 0)
        if current and size + extra > config.max_chars:
            yield tuple(current)
            budget = min(config.overlap_chars, config.max_chars - len(part.text) - len(SEPARATOR))
            current = _overlap(current, budget)
            size = sum(len(p.text) for p in current) + max(0, len(current) - 1) * len(SEPARATOR)
        size += len(part.text) + (len(SEPARATOR) if current else 0)
        current.append(part)
    if current:
        yield tuple(current)


class DocumentChunker:
    def __init__(self, config: ChunkingConfig | None = None):
        self.config = config if config is not None else ChunkingConfig()
        if not isinstance(self.config, ChunkingConfig):
            raise TypeError("config must be validated ChunkingConfig")

    def chunk(
        self, document: Documentation, metadata: DocumentMetadata
    ) -> tuple[DocumentChunk, ...]:
        _validate_document(document)
        if not isinstance(metadata, DocumentMetadata):
            raise TypeError("metadata must be validated DocumentMetadata")
        # Hash each block separately to avoid a second full-document JSON allocation.
        parsed_hash = hashlib.sha256()
        for block in document.blocks:
            parsed_hash.update(_digest(asdict(block)).encode("ascii"))
        document_id = "doc_" + _digest(
            {
                "metadata": metadata.model_dump(),
                "source_url": document.source_url,
                "source_hash": document.content_sha256,
                "parser_revision": document.parser_revision,
                "parsed_hash": parsed_hash.hexdigest(),
            }
        )
        chunks: list[DocumentChunk] = []
        hierarchy: list[tuple[int, str]] = []
        section: list[tuple[int, DocumentBlock]] = []
        anchor = document.source_url

        def emit() -> None:
            path = tuple(title for _, title in hierarchy)

            def parts() -> Iterator[ChunkPart]:
                for index, block in section:
                    limit = self.config.max_chars
                    if (
                        block.kind == "text"
                        and len(block.text) > limit
                        and self.config.overlap_chars
                    ):
                        # Leave room for useful context when splitting long prose.
                        # At least half the budget remains available for new content.
                        limit -= min(self.config.overlap_chars + len(SEPARATOR), limit // 2)
                    for start, end in _ranges(block.text, limit, block.kind == "code"):
                        yield ChunkPart(
                            block.kind,
                            block.text[start:end],
                            block.source_url,
                            index,
                            start,
                            end,
                            block.language,
                        )

            for packed in _pack(parts(), self.config):
                if len(chunks) >= self.config.max_chunks:
                    raise DocumentTooLarge("Document exceeds the configured chunk count limit")
                content = SEPARATOR.join(part.text for part in packed)
                content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
                novel = next(part for part in packed if not part.is_overlap)
                source = novel.source_url if "#" in novel.source_url else anchor
                index = len(chunks)
                chunk_id = "chunk_" + _digest(
                    {
                        "document_id": document_id,
                        "config": self.config.model_dump(),
                        "revision": CHUNKER_REVISION,
                        "index": index,
                        "content_hash": content_hash,
                        "heading_path": path,
                        "source_url": source,
                        "parts": [asdict(part) for part in packed],
                    }
                )
                chunks.append(
                    DocumentChunk(
                        chunk_id,
                        document_id,
                        metadata.library_name,
                        metadata.version,
                        path,
                        source,
                        content_hash,
                        index,
                        content,
                        packed,
                        CHUNKER_REVISION,
                    )
                )

        for index, block in enumerate(document.blocks):
            if not block.text.strip():
                continue
            if block.kind == "heading":
                emit()
                section = []
                # Validation established an integer level; keep the local assertion
                # so static type checkers can narrow the existing parsed-block model.
                assert block.level is not None
                while hierarchy and hierarchy[-1][0] >= block.level:
                    hierarchy.pop()
                hierarchy.append((block.level, block.text.strip()))
                anchor = block.source_url
            section.append((index, block))
        emit()
        return tuple(chunks)
