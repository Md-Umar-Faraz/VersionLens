from dataclasses import FrozenInstanceError, replace
from unittest.mock import Mock

import pytest
from embedding_support import PROFILE, FakeProvider, MemoryRepository, make_chunks
from pydantic import ValidationError

from app.database.contracts import CorpusNotFound, SearchHit, StorageError, prepare_plan
from app.retrieval import HybridConfig, HybridSearch, KeywordSearch, RetrievalError, SemanticSearch
from app.retrieval.fusion import reciprocal_rank_fusion
from app.services.embeddings.errors import ModelUnavailable
from app.services.indexing import IndexingService

CHUNKS = tuple(make_chunks(text)[0] for text in ("async one", "thread two", "file three"))
SCOPE = prepare_plan(CHUNKS, PROFILE, "r1").scope


def hit(index, score=0.5):
    return SearchHit(CHUNKS[index], score, SCOPE)


def test_rrf_exact_math_and_component_evidence():
    result = reciprocal_rank_fusion(
        [hit(0, 0.99), hit(1, 0.8)], [hit(1, 4.0), hit(2, 2.0)], SCOPE, HybridConfig()
    )
    best = result.hits[0]
    assert best.chunk == CHUNKS[1] and best.rank == 1
    assert best.rrf_score == pytest.approx(1 / 62 + 1 / 61)
    assert (best.semantic_rank, best.keyword_rank) == (2, 1)
    assert (best.semantic_score, best.keyword_score) == (0.8, 4.0)
    assert result.scope == SCOPE and result.algorithm == "weighted-rrf-v1"
    assert result.config == HybridConfig()
    with pytest.raises(FrozenInstanceError):
        best.rank = 9


def test_fusion_uses_ranks_not_raw_score_scales():
    a = reciprocal_rank_fusion(
        [hit(0, 0.9), hit(1, 0.8)], [hit(2, 1e10), hit(1, 1e5)], SCOPE, HybridConfig()
    )
    b = reciprocal_rank_fusion(
        [hit(0, -0.1), hit(1, -0.9)], [hit(2, 0.001), hit(1, 0.0001)], SCOPE, HybridConfig()
    )
    assert [(h.chunk.chunk_id, h.rrf_score) for h in a.hits] == [
        (h.chunk.chunk_id, h.rrf_score) for h in b.hits
    ]


def test_weights_and_k_change_scores_predictably():
    config = HybridConfig(rrf_k=10, semantic_weight=2.0, keyword_weight=1.0)
    result = reciprocal_rank_fusion([hit(0)], [hit(1)], SCOPE, config, top_k=1)
    assert len(result.hits) == 1 and result.hits[0].chunk == CHUNKS[0]
    assert result.hits[0].rrf_score == pytest.approx(2 / 11)
    assert result.hits[0].keyword_rank is None and result.hits[0].keyword_score is None


def test_duplicates_are_counted_once_and_unique_ranks_are_contiguous():
    result = reciprocal_rank_fusion(
        [hit(0), hit(0), hit(1)], [hit(1), hit(1)], SCOPE, HybridConfig()
    )
    assert len(result.hits) == 2
    assert result.hits[0].chunk == CHUNKS[1]
    assert result.hits[0].semantic_rank == 2
    assert result.hits[0].rrf_score == pytest.approx(1 / 62 + 1 / 61)


@pytest.mark.parametrize("same_branch", [True, False])
def test_conflicting_chunk_metadata_is_never_merged(same_branch):
    conflicting = replace(
        hit(0), chunk=replace(CHUNKS[0], source_url=CHUNKS[0].source_url + "#changed")
    )
    semantic, keyword = ([hit(0), conflicting], []) if same_branch else ([hit(0)], [conflicting])
    with pytest.raises(RetrievalError, match="conflicting metadata"):
        reciprocal_rank_fusion(semantic, keyword, SCOPE, HybridConfig())


def test_ties_are_stable_by_chunk_id_and_no_inputs_are_mutated():
    semantic, keyword = [hit(0)], [hit(1)]
    result = reciprocal_rank_fusion(semantic, keyword, SCOPE, HybridConfig())
    assert [h.chunk.chunk_id for h in result.hits] == sorted(
        [CHUNKS[0].chunk_id, CHUNKS[1].chunk_id]
    )
    assert semantic == [hit(0)] and keyword == [hit(1)]


@pytest.mark.parametrize("semantic,keyword", [([], []), ([hit(0)], []), ([], [hit(0)])])
def test_empty_branches_are_valid_results(semantic, keyword):
    result = reciprocal_rank_fusion(semantic, keyword, SCOPE, HybridConfig())
    assert len(result.hits) == bool(semantic or keyword)


@pytest.mark.parametrize(
    "changes",
    [
        {"version": "2.0"},
        {"library_name": "other"},
        {"corpus_id": "corpus_" + "a" * 64},
        {"profile_id": "profile_" + "a" * 64},
    ],
)
def test_fusion_rejects_each_wrong_scope_dimension(changes):
    wrong = type(SCOPE)(**(SCOPE.model_dump() | changes))
    with pytest.raises(RetrievalError, match="scope"):
        reciprocal_rank_fusion([replace(hit(0), scope=wrong)], [], SCOPE, HybridConfig())


def test_scope_check_also_validates_chunk_metadata():
    wrong = replace(hit(0), chunk=replace(CHUNKS[0], version="2.0"))
    with pytest.raises(RetrievalError):
        reciprocal_rank_fusion([], [wrong], SCOPE, HybridConfig())


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_branch_scores_are_rejected(score):
    with pytest.raises(RetrievalError):
        reciprocal_rank_fusion([hit(0, score)], [], SCOPE, HybridConfig())


def test_branch_cannot_exceed_requested_candidate_count():
    with pytest.raises(RetrievalError, match="candidate limit"):
        reciprocal_rank_fusion([hit(0), hit(1)], [], SCOPE, HybridConfig(semantic_candidates=1))


@pytest.mark.parametrize(
    "options",
    [
        {"semantic_candidates": 0},
        {"keyword_candidates": 101},
        {"semantic_candidates": True},
        {"rrf_k": 0},
        {"rrf_k": True},
        {"semantic_weight": 0.0},
        {"keyword_weight": -1.0},
        {"semantic_weight": float("inf")},
        {"keyword_weight": float("nan")},
    ],
)
def test_invalid_config(options):
    with pytest.raises(ValidationError):
        HybridConfig(**options)


@pytest.mark.parametrize(
    "query,top_k",
    [
        ("", 5),
        (" \n", 5),
        ("bad\x00query", 5),
        ("\ud800", 5),
        ("x" * 64001, 5),
        ("q", 0),
        ("q", 101),
        ("q", True),
    ],
)
def test_bad_request_is_rejected_before_either_branch(query, top_k):
    semantic, keyword = Mock(), Mock()
    with pytest.raises(ValueError):
        HybridSearch(semantic, keyword).search(query, SCOPE, top_k=top_k)
    semantic.search.assert_not_called()
    keyword.search.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        StorageError("private"),
        ModelUnavailable("private"),
        CorpusNotFound("private"),
        RuntimeError("private"),
    ],
)
@pytest.mark.parametrize("branch", ["semantic", "keyword"])
def test_branch_failures_never_return_partial_success(error, branch):
    semantic, keyword = Mock(), Mock()
    semantic.search.return_value = (hit(0),)
    keyword.search.return_value = (hit(1),)
    {"semantic": semantic, "keyword": keyword}[branch].search.side_effect = error
    with pytest.raises(RetrievalError) as caught:
        HybridSearch(semantic, keyword).search("query", SCOPE)
    assert caught.value.__cause__ is error and "private" not in str(caught.value)
    if branch == "semantic":
        keyword.search.assert_not_called()


def test_hybrid_passes_same_scope_and_bounded_config_to_branches():
    semantic, keyword = Mock(), Mock()
    semantic.search.return_value = (hit(0),)
    keyword.search.return_value = ()
    result = HybridSearch(
        semantic, keyword, HybridConfig(semantic_candidates=8, keyword_candidates=12)
    ).search("query", SCOPE, top_k=2)
    semantic.search.assert_called_once_with("query", SCOPE, top_k=8)
    keyword.search.assert_called_once_with("query", SCOPE, top_k=12)
    assert len(result.hits) == 1


def test_keyword_standalone_needs_no_embedding_provider():
    repo = Mock()
    repo.keyword_search.return_value = (hit(0),)
    assert KeywordSearch(repo).search("async", SCOPE) == (hit(0),)
    repo.keyword_search.assert_called_once_with(SCOPE, "async", 5)
    repo.keyword_search.return_value = ()
    assert KeywordSearch(repo).search("missing", SCOPE) == ()
    repo.keyword_search.side_effect = CorpusNotFound("missing")
    with pytest.raises(CorpusNotFound):
        KeywordSearch(repo).search("missing", SCOPE)


def test_semantic_standalone_is_unchanged_after_hybrid_use():
    provider, repo = FakeProvider(), MemoryRepository()
    scope = IndexingService(provider, repo).index(CHUNKS, revision="r1")
    semantic = SemanticSearch(provider, repo)
    before = semantic.search("async", scope)
    keyword = Mock()
    keyword.search.return_value = ()
    HybridSearch(semantic, keyword).search("async", scope)
    assert semantic.search("async", scope) == before
