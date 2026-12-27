"""Explicit bounded indexing; no API startup work and no partial publication."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from urllib.parse import urldefrag

from app.database.contracts import CorpusScope, IndexPlan, VectorRepository, prepare_plan
from app.ingestion.chunk_models import DocumentChunk
from app.services.embeddings.base import EmbeddingProvider
from app.services.embeddings.errors import EmbeddingError, InputTooLong
from app.services.embeddings.models import Vector, validate_vectors


@dataclass(frozen=True)
class PublicationReport:
    corpus_id: str
    library_name: str
    version: str
    revision: str
    profile_id: str
    embedding_dimension: int
    document_count: int
    chunk_count: int
    unique_embedding_count: int
    source_urls: tuple[str, ...]


def validate_publication(
    plan: IndexPlan,
    vectors: Mapping[str, Vector],
    *,
    expected_source_urls: Sequence[str] | None = None,
    min_documents: int = 1,
    min_chunks: int = 1,
) -> PublicationReport:
    """Verify counts, metadata, dimensions, URLs, and embeddings before publishing."""
    if type(min_documents) is not int or min_documents < 1:
        raise ValueError("min_documents must be a positive integer")
    if type(min_chunks) is not int or min_chunks < 1:
        raise ValueError("min_chunks must be a positive integer")
    verified = prepare_plan(plan.chunks, plan.profile, plan.revision)
    if verified != plan:
        raise ValueError("Publication plan failed manifest verification")
    document_ids = {chunk.document_id for chunk in plan.chunks}
    if len(document_ids) < min_documents:
        raise ValueError(
            f"Publication requires at least {min_documents} documents, found {len(document_ids)}"
        )
    if len(plan.chunks) < min_chunks:
        raise ValueError(
            f"Publication requires at least {min_chunks} chunks, found {len(plan.chunks)}"
        )
    expected_meta = (plan.scope.library_name, plan.scope.version)
    if any((chunk.library_name, chunk.version) != expected_meta for chunk in plan.chunks):
        raise ValueError("Chunk version metadata does not match corpus scope")
    actual_urls = tuple(sorted({urldefrag(chunk.source_url)[0] for chunk in plan.chunks}))
    if expected_source_urls is not None:
        required_urls = {urldefrag(url)[0] for url in expected_source_urls}
        missing_urls = sorted(required_urls - set(actual_urls))
        if missing_urls:
            raise ValueError(f"Publication is missing expected source URLs: {missing_urls}")
    expected_hashes = {chunk.content_hash for chunk in plan.chunks}
    if set(vectors) != expected_hashes:
        raise EmbeddingError("Chunk-to-embedding mapping is incomplete or has unexpected keys")
    for content_hash in expected_hashes:
        vector = vectors[content_hash]
        validate_vectors([vector], 1, plan.profile)
        if len(vector) != plan.profile.dimension:
            raise EmbeddingError("Embedding dimension does not match profile")
    return PublicationReport(
        corpus_id=plan.scope.corpus_id,
        library_name=plan.scope.library_name,
        version=plan.scope.version,
        revision=plan.revision,
        profile_id=plan.profile.profile_id,
        embedding_dimension=plan.profile.dimension,
        document_count=len(document_ids),
        chunk_count=len(plan.chunks),
        unique_embedding_count=len(expected_hashes),
        source_urls=actual_urls,
    )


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
        self.last_report: PublicationReport | None = None

    def index(
        self,
        chunks: Sequence[DocumentChunk],
        *,
        revision: str,
        expected_source_urls: Sequence[str] | None = None,
        min_documents: int = 1,
        min_chunks: int = 1,
    ) -> CorpusScope | None:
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
        report = validate_publication(
            plan,
            vectors,
            expected_source_urls=expected_source_urls,
            min_documents=min_documents,
            min_chunks=min_chunks,
        )
        self.repository.publish(plan, vectors)
        self.last_report = report
        return plan.scope
