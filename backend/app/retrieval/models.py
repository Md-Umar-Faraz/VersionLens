"""Validated retrieval settings and immutable, provenance-preserving results."""

import re
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from app.database.contracts import CorpusScope, SearchHit
from app.ingestion.chunk_models import DocumentChunk


class RetrievalError(Exception):
    """A branch failed or violated its contract; no partial hybrid result is returned."""


class HybridConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    semantic_candidates: int = Field(default=50, ge=1, le=100)
    keyword_candidates: int = Field(default=50, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1, le=10_000)
    semantic_weight: float = Field(default=1.0, gt=0, le=1000, allow_inf_nan=False)
    keyword_weight: float = Field(default=1.0, gt=0, le=1000, allow_inf_nan=False)


@dataclass(frozen=True)
class HybridHit:
    """Single fused hit; ``rank`` reflects final ordering while ``rrf_score`` keeps exact RRF.

    For bounded section-sibling additions not directly retrieved by either branch,
    ``rrf_score`` is ``0.0`` and branch ranks/scores remain ``None``.
    """

    chunk: DocumentChunk
    rank: int
    rrf_score: float
    semantic_rank: int | None
    keyword_rank: int | None
    semantic_score: float | None
    keyword_score: float | None


@dataclass(frozen=True)
class HybridResult:
    scope: CorpusScope
    config: HybridConfig
    hits: tuple[HybridHit, ...]
    algorithm: str = "weighted-rrf-v1"


class RankedRetriever(Protocol):
    def search(
        self, query: str, scope: CorpusScope, *, top_k: int = 5
    ) -> tuple[SearchHit, ...]: ...


def validate_request(query: str, top_k: int) -> None:
    if (
        not isinstance(query, str)
        or not query.strip()
        or len(query) > 64_000
        or any(ord(c) < 32 and c not in "\t\n\r" or ord(c) == 127 for c in query)
    ):
        raise ValueError("Query must be nonempty bounded text without binary controls")
    try:
        query.encode("utf-8")
    except UnicodeError as error:
        raise ValueError("Query must be valid Unicode") from error
    validate_top_k(top_k)


def validate_top_k(top_k: int) -> None:
    if type(top_k) is not int or not 1 <= top_k <= 100:
        raise ValueError("top_k must be from 1 to 100")


_TERM_STOP_WORDS = frozenset(
    "a an the and or of to in on for from with by as is are was be does do how what "
    "which according documentation document explain its it this that".split()
)


def normalized_terms(
    text: str,
    *,
    stop_words: frozenset[str] = _TERM_STOP_WORDS,
    min_len: int = 1,
) -> frozenset[str]:
    """Normalize prose and CamelCase/snake_case identifiers into token sets."""
    words: set[str] = set()
    for raw in re.findall(r"[^\W_]+(?:_[^\W_]+)*", text):
        word = raw.casefold()
        normalized_word = (
            word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word
        )
        if len(normalized_word) >= min_len and word not in stop_words and not word.isdecimal():
            words.add(normalized_word)
        for camel in re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+", raw):
            part = camel.casefold()
            normalized_part = (
                part[:-1]
                if len(part) > 3 and part.endswith("s") and not part.endswith("ss")
                else part
            )
            if (
                part != word
                and len(normalized_part) >= min_len
                and part not in stop_words
                and not part.isdecimal()
            ):
                words.add(normalized_part)
    return frozenset(words)
