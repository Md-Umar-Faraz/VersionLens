"""Independent keyword retrieval, with no embedding/model dependency."""

import math

from app.database.contracts import CorpusScope, KeywordRepository, SearchHit
from app.retrieval.models import RetrievalError, validate_request


class KeywordSearch:
    def __init__(self, repository: KeywordRepository):
        self.repository = repository

    def search(self, query: str, scope: CorpusScope, *, top_k: int = 5) -> tuple[SearchHit, ...]:
        validate_request(query, top_k)
        hits = self.repository.keyword_search(scope, query, top_k)
        if len(hits) > top_k or any(
            hit.scope != scope
            or (hit.chunk.library_name, hit.chunk.version) != (scope.library_name, scope.version)
            or not math.isfinite(hit.score)
            or hit.score < 0
            for hit in hits
        ):
            raise RetrievalError("Keyword repository violated retrieval contract")
        return hits
