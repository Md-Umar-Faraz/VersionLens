"""Exact, explicit corpus-scoped semantic retrieval, without generation."""

from app.database.contracts import CorpusScope, SearchHit, VectorRepository
from app.services.embeddings.base import EmbeddingProvider
from app.services.embeddings.errors import EmbeddingError
from app.services.embeddings.models import validate_vectors
from app.services.indexing import preflight


class SemanticSearch:
    def __init__(self, provider: EmbeddingProvider, repository: VectorRepository):
        self.provider = provider
        self.repository = repository

    def search(self, query: str, scope: CorpusScope, *, top_k: int = 5) -> tuple[SearchHit, ...]:
        if not isinstance(query, str) or not query.strip() or len(query) > 64_000:
            raise ValueError("Query must be nonempty text of at most 64000 characters")
        if type(top_k) is not int or not 1 <= top_k <= 100:
            raise ValueError("top_k must be from 1 to 100")
        profile = self.provider.profile
        if scope.profile_id != profile.profile_id:
            raise ValueError("Query embedding profile does not match corpus scope")
        preflight(self.provider, [query])
        try:
            vector = validate_vectors(self.provider.embed([query]), 1, profile)[0]
        except EmbeddingError:
            raise
        except Exception as error:
            raise EmbeddingError("Query embedding failed") from error
        if self.provider.profile != profile:
            raise EmbeddingError("Embedding profile changed during search")
        hits = self.repository.search(scope, profile, vector, top_k)
        if any(
            hit.scope != scope
            or (hit.chunk.library_name, hit.chunk.version) != (scope.library_name, scope.version)
            for hit in hits
        ):
            raise EmbeddingError("Repository violated retrieval scope")
        return hits
