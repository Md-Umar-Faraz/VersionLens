"""Immutable model identity and numerical validation shared by all adapters."""

import hashlib
import json
import math
from collections.abc import Sequence
from numbers import Real
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.services.embeddings.errors import InvalidEmbedding

type Vector = tuple[float, ...]


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


class EmbeddingProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    model_name: str = Field(min_length=1, max_length=200)
    model_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    dimension: int = Field(ge=1, le=2000)
    max_tokens: int = Field(ge=3, le=8192)
    tokenizer_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    implementation: str = Field(min_length=1, max_length=200)
    preprocessing: Literal["chunk-content-v1"] = "chunk-content-v1"
    normalized: Literal[True] = True

    @field_validator("model_name", "implementation")
    @classmethod
    def validate_labels(cls, value: str) -> str:
        if value != value.strip() or any(ord(c) < 32 or ord(c) == 127 for c in value):
            raise ValueError("Embedding labels must be nonblank and control-free")
        value.encode("utf-8")
        return value

    @property
    def profile_id(self) -> str:
        return "profile_" + digest(self.model_dump())


def validate_vectors(
    values: Sequence[Sequence[float]], count: int, profile: EmbeddingProfile
) -> tuple[Vector, ...]:
    if len(values) != count:
        raise InvalidEmbedding("Embedding count does not match input count")
    result = []
    for row in values:
        if len(row) != profile.dimension:
            raise InvalidEmbedding("Embedding dimension does not match profile")
        if any(isinstance(v, bool) or not isinstance(v, Real) for v in row):
            raise InvalidEmbedding("Embedding values must be real numbers")
        vector = tuple(float(v) for v in row)
        if not all(math.isfinite(v) for v in vector):
            raise InvalidEmbedding("Embedding values must be finite")
        norm = math.hypot(*vector)
        if not math.isclose(norm, 1.0, rel_tol=1e-4, abs_tol=1e-4):
            raise InvalidEmbedding("Embedding must be nonzero and L2 normalized")
        result.append(vector)
    return tuple(result)
