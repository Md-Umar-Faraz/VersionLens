"""Embedding contracts and lazy local adapters; importing this package loads no model."""

from app.services.embeddings.base import EmbeddingProvider
from app.services.embeddings.models import EmbeddingProfile, Vector

__all__ = ["EmbeddingProfile", "EmbeddingProvider", "Vector"]
