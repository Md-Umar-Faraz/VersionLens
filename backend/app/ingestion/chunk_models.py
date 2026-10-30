"""Immutable chunks and explicit, validated chunking inputs."""

from dataclasses import dataclass
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DocumentMetadata(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    library_name: str = Field(min_length=1, max_length=200)
    version: str = Field(min_length=1, max_length=100)

    @field_validator("library_name", "version")
    @classmethod
    def validate_labels(cls, value: str) -> str:
        if value != value.strip() or any(ord(c) < 32 or ord(c) == 127 for c in value):
            raise ValueError("Metadata labels must not have surrounding whitespace or controls")
        value.encode("utf-8")
        return value

    @field_validator("version")
    @classmethod
    def require_release(cls, value: str) -> str:
        if value.lower() in {"latest", "stable", "main", "master", "head", "nightly"}:
            raise ValueError("An explicit release label is required, not a moving alias")
        return value


class ChunkingConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    max_chars: int = Field(default=2000, ge=32, le=64_000)
    overlap_chars: int = Field(default=200, ge=0)
    max_chunks: int = Field(default=10_000, ge=1, le=100_000)

    @model_validator(mode="after")
    def validate_overlap(self) -> Self:
        if self.overlap_chars >= self.max_chars:
            raise ValueError("overlap_chars must be smaller than max_chars")
        return self


@dataclass(frozen=True)
class ChunkPart:
    """An exact substring of a parsed source block; offsets count Unicode characters."""

    kind: Literal["heading", "text", "code"]
    text: str
    source_url: str
    block_index: int
    start_char: int
    end_char: int
    language: str | None = None
    is_overlap: bool = False


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    document_id: str
    library_name: str
    version: str
    heading_path: tuple[str, ...]
    source_url: str
    content_hash: str
    chunk_index: int
    content: str
    parts: tuple[ChunkPart, ...]
    chunker_revision: str = "1"
