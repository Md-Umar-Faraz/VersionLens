"""Bounded hybrid retrieval; either branch failure fails the complete request."""

from app.database.contracts import CorpusScope
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.models import (
    HybridConfig,
    HybridResult,
    RankedRetriever,
    RetrievalError,
    validate_request,
)


class HybridSearch:
    def __init__(
        self,
        semantic: RankedRetriever,
        keyword: RankedRetriever,
        config: HybridConfig | None = None,
    ):
        self.semantic = semantic
        self.keyword = keyword
        self.config = config if config is not None else HybridConfig()

    def search(self, query: str, scope: CorpusScope, *, top_k: int = 5) -> HybridResult:
        validate_request(query, top_k)
        # Sequential execution keeps provider/thread ownership unchanged. Empty
        # results are valid; exceptions never become a successful degraded search.
        try:
            semantic = self.semantic.search(query, scope, top_k=self.config.semantic_candidates)
        except Exception as error:
            raise RetrievalError(
                "Semantic retrieval branch failed; no hybrid result returned"
            ) from error
        try:
            keyword = self.keyword.search(query, scope, top_k=self.config.keyword_candidates)
        except Exception as error:
            raise RetrievalError(
                "Keyword retrieval branch failed; no hybrid result returned"
            ) from error
        return reciprocal_rank_fusion(semantic, keyword, scope, self.config, top_k=top_k)
