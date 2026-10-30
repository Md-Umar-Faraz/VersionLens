"""Immutable fetched-document records. These are not versioned database entities."""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal


@dataclass(frozen=True)
class DocumentBlock:
    kind: Literal["heading", "text", "code"]
    text: str
    source_url: str
    level: int | None = None
    language: str | None = None


@dataclass(frozen=True)
class Documentation:
    requested_url: str
    source_url: str
    title: str | None
    content_type: str
    content_sha256: str
    fetched_at: datetime
    blocks: tuple[DocumentBlock, ...]
    parser_revision: str = "1"
