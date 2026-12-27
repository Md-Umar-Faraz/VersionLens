"""Storage-neutral immutable indexing and search contracts."""

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Protocol
from urllib.parse import urldefrag, urlsplit

from pydantic import BaseModel, ConfigDict, Field

from app.ingestion.chunk_models import ChunkPart, DocumentChunk, DocumentMetadata
from app.services.embeddings.models import EmbeddingProfile, Vector, digest


class StorageError(Exception):
    """A storage operation failed without publishing a partial corpus."""


class MetadataConflict(StorageError):
    """An immutable identity was reused for different data."""


class CorpusNotFound(StorageError):
    """No ready corpus exists for this exact scope."""


class CorpusScope(DocumentMetadata):
    corpus_id: str = Field(pattern=r"^corpus_[0-9a-f]{64}$")
    profile_id: str = Field(pattern=r"^profile_[0-9a-f]{64}$")


class CorpusRevision(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    scope: CorpusScope
    revision: str = Field(min_length=1, max_length=200)
    document_count: int = Field(ge=1)
    chunk_count: int = Field(ge=1)
    clean_parser: bool
    preferred: bool


@dataclass(frozen=True)
class IndexPlan:
    scope: CorpusScope
    profile: EmbeddingProfile
    revision: str
    manifest_hash: str
    chunks: tuple[DocumentChunk, ...]


@dataclass(frozen=True)
class SearchHit:
    chunk: DocumentChunk
    score: float
    scope: CorpusScope


def prepare_plan(
    chunks: Sequence[DocumentChunk], profile: EmbeddingProfile, revision: str
) -> IndexPlan:
    try:
        return _prepare_plan(chunks, profile, revision)
    except (AttributeError, TypeError, UnicodeError) as error:
        raise ValueError("Malformed chunk metadata or provenance") from error


def _prepare_plan(
    chunks: Sequence[DocumentChunk], profile: EmbeddingProfile, revision: str
) -> IndexPlan:
    """Validate caller-owned dataclasses before any model or database operation."""
    if not chunks or len(chunks) > 10_000:
        raise ValueError("A corpus requires 1 to 10000 chunks")
    if (
        not isinstance(revision, str)
        or not 1 <= len(revision) <= 200
        or revision != revision.strip()
        or any(ord(c) < 32 or ord(c) == 127 for c in revision)
    ):
        raise ValueError("An explicit bounded ingestion revision is required")
    revision.encode("utf-8")
    first = chunks[0]
    if not isinstance(first, DocumentChunk) or not isinstance(profile, EmbeddingProfile):
        raise ValueError("Validated chunks and an embedding profile are required")
    metadata = DocumentMetadata(library_name=first.library_name, version=first.version)
    seen: set[str] = set()
    documents: dict[str, tuple[str, list[int]]] = {}
    total = 0
    for chunk in chunks:
        if not isinstance(chunk, DocumentChunk):
            raise ValueError("Expected DocumentChunk records")
        if (chunk.library_name, chunk.version) != (metadata.library_name, metadata.version):
            raise ValueError("All chunks must belong to the same library and exact version")
        if (
            not re.fullmatch(r"chunk_[0-9a-f]{64}", chunk.chunk_id)
            or not re.fullmatch(r"doc_[0-9a-f]{64}", chunk.document_id)
            or chunk.chunk_id in seen
            or type(chunk.chunk_index) is not int
            or chunk.chunk_index < 0
        ):
            raise ValueError("Invalid or duplicate chunk identity/index")
        seen.add(chunk.chunk_id)
        if (
            not isinstance(chunk.content, str)
            or not chunk.content.strip()
            or len(chunk.content) > 64_000
            or hashlib.sha256(chunk.content.encode("utf-8")).hexdigest() != chunk.content_hash
            or any(ord(c) < 32 and c not in "\t\n\r" or ord(c) == 127 for c in chunk.content)
        ):
            raise ValueError("Invalid chunk content or content hash")
        if (
            not isinstance(chunk.heading_path, tuple)
            or len(chunk.heading_path) > 6
            or any(
                not isinstance(h, str) or not 1 <= len(h) <= 4096 or "\x00" in h
                for h in chunk.heading_path
            )
            or not isinstance(chunk.parts, tuple)
            or not chunk.parts
            or len(chunk.parts) > 100_000
            or not isinstance(chunk.chunker_revision, str)
            or not 1 <= len(chunk.chunker_revision) <= 100
            or "\x00" in chunk.chunker_revision
        ):
            raise ValueError("Invalid chunk provenance")
        url = urlsplit(chunk.source_url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or len(chunk.source_url) > 8192
            or any(c.isspace() or ord(c) < 32 for c in chunk.source_url)
            or "\\" in chunk.source_url
        ):
            raise ValueError("Invalid chunk source URL")
        _ = url.port
        base = urldefrag(chunk.source_url)[0]
        for part in chunk.parts:
            if (
                not isinstance(part, ChunkPart)
                or part.kind not in {"heading", "text", "code"}
                or type(part.block_index) is not int
                or part.block_index < 0
                or type(part.start_char) is not int
                or type(part.end_char) is not int
                or part.start_char < 0
                or part.end_char - part.start_char != len(part.text)
                or urldefrag(part.source_url)[0] != base
                or len(part.source_url) > 8192
                or any(c.isspace() or ord(c) < 32 for c in part.source_url)
                or type(part.is_overlap) is not bool
                or part.is_overlap
                and part.kind != "text"
                or part.language is not None
                and (
                    part.kind != "code"
                    or not isinstance(part.language, str)
                    or len(part.language) > 200
                    or "\x00" in part.language
                )
            ):
                raise ValueError("Invalid chunk source span")
        if "\n\n".join(p.text for p in chunk.parts) != chunk.content or not any(
            not p.is_overlap for p in chunk.parts
        ):
            raise ValueError("Chunk content does not match its source parts")
        previous_base, indexes = documents.setdefault(chunk.document_id, (base, []))
        if previous_base != base:
            raise ValueError("Document source is inconsistent")
        indexes.append(chunk.chunk_index)
        total += len(chunk.content) + len(str(asdict(chunk)))
        if total > 32 * 1024 * 1024:
            raise ValueError("Corpus exceeds the bounded indexing input size")
    if any(sorted(indexes) != list(range(len(indexes))) for _, indexes in documents.values()):
        raise ValueError("Supply one complete contiguous chunk set per document")
    ordered = tuple(sorted(chunks, key=lambda c: c.chunk_id))
    manifest = digest([digest(asdict(c)) for c in ordered])
    scope = CorpusScope(
        **metadata.model_dump(),
        profile_id=profile.profile_id,
        corpus_id="corpus_"
        + digest([metadata.model_dump(), revision, profile.profile_id, manifest]),
    )
    return IndexPlan(scope, profile, revision, manifest, ordered)


class VectorRepository(Protocol):
    def contains(self, plan: IndexPlan) -> bool: ...

    def cached(self, profile: EmbeddingProfile, hashes: Sequence[str]) -> dict[str, Vector]: ...

    def publish(self, plan: IndexPlan, vectors: Mapping[str, Vector]) -> None:
        """Atomically publish a complete immutable corpus, or roll back all writes."""
        ...

    def search(
        self, scope: CorpusScope, profile: EmbeddingProfile, vector: Vector, top_k: int
    ) -> tuple[SearchHit, ...]: ...


class KeywordRepository(Protocol):
    def keyword_search(self, scope: CorpusScope, query: str, top_k: int) -> tuple[SearchHit, ...]:
        """Return keyword-ranked chunks from this exact ready corpus, or raise."""
        ...
