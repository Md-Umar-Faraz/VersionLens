"""Explicit bounded indexing; no API startup work and no partial publication."""

from collections.abc import Sequence

from app.database.contracts import CorpusScope, VectorRepository, prepare_plan
from app.ingestion.chunk_models import DocumentChunk
from app.services.embeddings.base import EmbeddingProvider
from app.services.embeddings.errors import EmbeddingError, InputTooLong
from app.services.embeddings.models import validate_vectors


def preflight(provider: EmbeddingProvider, texts: Sequence[str]) -> None:
    try:
        counts = provider.token_counts(texts)
    except EmbeddingError:
        raise
    except Exception as error:
        raise EmbeddingError("Embedding token preflight failed") from error
    if len(counts) != len(texts) or any(type(n) is not int or n <= 0 for n in counts):
        raise EmbeddingError("Provider returned invalid token counts")
    oversized = [i for i, count in enumerate(counts) if count > provider.profile.max_tokens]
    if oversized:
        raise InputTooLong(
            f"{len(oversized)} inputs exceed {provider.profile.max_tokens} tokens; "
            f"first input indexes: {oversized[:20]}. Re-chunk explicitly; no data was published."
        )


class IndexingService:
    def __init__(
        self, provider: EmbeddingProvider, repository: VectorRepository, batch_size: int = 16
    ):
        if type(batch_size) is not int or not 1 <= batch_size <= 64:
            raise ValueError("batch_size must be from 1 to 64")
        self.provider = provider
        self.repository = repository
        self.batch_size = batch_size

    def index(self, chunks: Sequence[DocumentChunk], *, revision: str) -> CorpusScope | None:
        if not chunks:
            return None
        plan = prepare_plan(chunks, self.provider.profile, revision)
        if self.repository.contains(plan):
            return plan.scope
        # Preflight every chunk before encoding or writing. Cached content is not exempt.
        preflight(self.provider, [c.content for c in plan.chunks])
        texts = {chunk.content_hash: chunk.content for chunk in plan.chunks}
        vectors = self.repository.cached(plan.profile, list(texts))
        if set(vectors) - texts.keys():
            raise EmbeddingError("Repository returned unexpected cached embeddings")
        for vector in vectors.values():
            validate_vectors([vector], 1, plan.profile)
        missing = [h for h in texts if h not in vectors]
        for start in range(0, len(missing), self.batch_size):
            keys = missing[start : start + self.batch_size]
            try:
                encoded = self.provider.embed([texts[h] for h in keys])
                valid = validate_vectors(encoded, len(keys), plan.profile)
            except EmbeddingError:
                raise
            except Exception as error:
                raise EmbeddingError("Embedding generation failed") from error
            vectors.update(zip(keys, valid, strict=True))
        if self.provider.profile != plan.profile:
            raise EmbeddingError("Embedding profile changed during indexing")
        self.repository.publish(plan, vectors)
        return plan.scope
