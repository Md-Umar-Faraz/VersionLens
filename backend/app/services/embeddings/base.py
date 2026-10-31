"""Replaceable document/query encoder contract. Providers must not silently truncate."""

from collections.abc import Sequence
from typing import Protocol

from app.services.embeddings.models import EmbeddingProfile, Vector


class EmbeddingProvider(Protocol):
    @property
    def profile(self) -> EmbeddingProfile: ...

    def token_counts(self, texts: Sequence[str]) -> tuple[int, ...]:
        """Count complete inputs including special tokens, without truncation."""
        ...

    def embed(self, texts: Sequence[str]) -> tuple[Vector, ...]: ...
