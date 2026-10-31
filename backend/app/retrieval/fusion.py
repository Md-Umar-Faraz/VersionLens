"""Pure weighted Reciprocal Rank Fusion; no database or model operations."""

import math
from collections.abc import Sequence

from app.database.contracts import CorpusScope, SearchHit
from app.retrieval.models import (
    HybridConfig,
    HybridHit,
    HybridResult,
    RetrievalError,
    validate_top_k,
)


def _unique(
    hits: Sequence[SearchHit], scope: CorpusScope, limit: int
) -> dict[str, tuple[int, SearchHit]]:
    if len(hits) > limit:
        raise RetrievalError("Retrieval branch exceeded the candidate limit")
    unique: dict[str, tuple[int, SearchHit]] = {}
    for hit in hits:
        if (
            hit.scope != scope
            or (hit.chunk.library_name, hit.chunk.version) != (scope.library_name, scope.version)
            or not math.isfinite(hit.score)
        ):
            raise RetrievalError("Retrieval branch violated scope or score contract")
        previous = unique.get(hit.chunk.chunk_id)
        if previous is not None:
            if previous[1].chunk != hit.chunk:
                raise RetrievalError("Duplicate chunk ID has conflicting metadata")
            continue
        # Rank after stable deduplication: a repeated row cannot boost its chunk
        # or push every subsequent unique candidate down in this branch.
        unique[hit.chunk.chunk_id] = (len(unique) + 1, hit)
    return unique


def reciprocal_rank_fusion(
    semantic: Sequence[SearchHit],
    keyword: Sequence[SearchHit],
    scope: CorpusScope,
    config: HybridConfig,
    *,
    top_k: int = 5,
) -> HybridResult:
    validate_top_k(top_k)
    branches = (
        _unique(semantic, scope, config.semantic_candidates),
        _unique(keyword, scope, config.keyword_candidates),
    )
    candidates = []
    for chunk_id in branches[0].keys() | branches[1].keys():
        sem = branches[0].get(chunk_id)
        lex = branches[1].get(chunk_id)
        if sem is not None and lex is not None and sem[1].chunk != lex[1].chunk:
            raise RetrievalError("Branches returned conflicting metadata for a chunk ID")
        selected = sem if sem is not None else lex
        assert selected is not None
        score = (config.semantic_weight / (config.rrf_k + sem[0]) if sem else 0.0) + (
            config.keyword_weight / (config.rrf_k + lex[0]) if lex else 0.0
        )
        candidates.append((chunk_id, selected[1].chunk, score, sem, lex))
    candidates.sort(key=lambda item: (-item[2], item[0]))
    hits = tuple(
        HybridHit(
            chunk,
            rank,
            score,
            sem[0] if sem else None,
            lex[0] if lex else None,
            sem[1].score if sem else None,
            lex[1].score if lex else None,
        )
        for rank, (_, chunk, score, sem, lex) in enumerate(candidates[:top_k], 1)
    )
    return HybridResult(scope, config, hits)
