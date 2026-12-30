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


def test_hybrid_top_k_prefers_explanatory_prose_and_recovers_siblings():
    from unittest.mock import Mock

    from app.database.contracts import CorpusScope, SearchHit
    from app.ingestion.chunk_models import ChunkPart, DocumentChunk
    from app.retrieval.hybrid import HybridSearch

    scope = CorpusScope(
        library_name="python",
        version="3.13.18",
        corpus_id="corpus_" + "a" * 64,
        profile_id="profile_" + "1" * 64,
    )
    tg_heading = ("Coroutines and tasks\u00b6", "Task groups\u00b6")
    term_heading = (*tg_heading, "Terminating a task group\u00b6")
    url = "https://docs.python.org/3.13/library/asyncio-task.html#task-groups"

    def make_chunk(
        cid: str,
        idx: int,
        hp: tuple[str, ...],
        prose: str,
        code: str = "",
    ) -> DocumentChunk:
        parts = [ChunkPart("heading", hp[-1], url, 0, 0, len(hp[-1]))]
        pieces = [hp[-1]]
        if prose:
            parts.append(ChunkPart("text", prose, url, 1, 0, len(prose)))
            pieces.append(prose)
        if code:
            parts.append(ChunkPart("code", code, url, 2, 0, len(code), language="python"))
            pieces.append(code)
        return DocumentChunk(
            chunk_id=cid,
            document_id="doc_asyncio",
            library_name="python",
            version="3.13.18",
            heading_path=hp,
            source_url=url,
            content_hash="h" * 64,
            chunk_index=idx,
            content="\n\n".join(pieces),
            parts=tuple(parts),
        )

    code_chunk = make_chunk("c_27", 27, term_heading, "Example:", "x = 1\n" * 40)
    def_chunk = make_chunk(
        "c_18",
        18,
        tg_heading,
        "asyncio.TaskGroup is an asynchronous context manager for running concurrent tasks. "
        "Use create_task() to schedule tasks inside the task group block cleanly.",
    )
    ver_chunk = make_chunk("c_06", 6, tg_heading, "Added in version 3.11.")
    sib_20 = make_chunk(
        "c_20",
        20,
        tg_heading,
        "The context manager waits for all tasks when exiting and raises ExceptionGroup.",
    )
    sib_21 = make_chunk(
        "c_21",
        21,
        tg_heading,
        "If one task fails with an exception, remaining tasks in the group are cancelled.",
    )
    filler_1 = make_chunk("c_30", 30, ("Coroutines and tasks\u00b6",), "Filler " * 20)
    filler_2 = make_chunk("c_31", 31, ("Coroutines and tasks\u00b6",), "Other " * 20)
    filler_3 = make_chunk("c_32", 32, ("Coroutines and tasks\u00b6",), "More " * 20)

    semantic = Mock()
    keyword = Mock()
    semantic.search.return_value = (
        SearchHit(code_chunk, 0.90, scope),
        SearchHit(def_chunk, 0.89, scope),
        SearchHit(ver_chunk, 0.75, scope),
        SearchHit(filler_1, 0.74, scope),
        SearchHit(filler_2, 0.73, scope),
        SearchHit(filler_3, 0.72, scope),
        SearchHit(sib_20, 0.65, scope),
        SearchHit(sib_21, 0.64, scope),
    )
    keyword.search.return_value = (
        SearchHit(code_chunk, 0.50, scope),
        SearchHit(def_chunk, 0.50, scope),
        SearchHit(ver_chunk, 0.30, scope),
    )

    result = HybridSearch(semantic, keyword).search(
        "What is asyncio.TaskGroup and how does it manage concurrent tasks?",
        scope,
        top_k=5,
    )
    ids = [hit.chunk.chunk_id for hit in result.hits]
    assert ids[0] == "c_18"
    assert "c_20" in ids
    assert "c_21" in ids
    assert "c_06" not in ids


def test_hybrid_queries_repository_section_siblings_and_rejects_bad_scope():
    from app.database.contracts import CorpusScope, SearchHit
    from app.ingestion.chunk_models import ChunkPart, DocumentChunk
    from app.retrieval.hybrid import HybridSearch
    from app.retrieval.keyword import KeywordSearch
    from app.retrieval.models import RetrievalError

    scope = CorpusScope(
        library_name="python",
        version="3.13.18",
        corpus_id="corpus_" + "a" * 64,
        profile_id="profile_" + "1" * 64,
    )
    wrong_scope = CorpusScope(
        library_name="python",
        version="3.12.16",
        corpus_id="corpus_" + "b" * 64,
        profile_id="profile_" + "1" * 64,
    )
    heading = ("Coroutines and tasks\u00b6", "Task groups\u00b6")
    url = "https://docs.python.org/3.13/library/asyncio-task.html#task-groups"

    def make_chunk(cid: str, idx: int, text: str, version: str = "3.13.18") -> DocumentChunk:
        parts = (
            ChunkPart("heading", heading[-1], url, 0, 0, len(heading[-1])),
            ChunkPart("text", text, url, 1, 0, len(text)),
        )
        return DocumentChunk(
            chunk_id=cid,
            document_id="doc_asyncio",
            library_name="python",
            version=version,
            heading_path=heading,
            source_url=url,
            content_hash="h" * 64,
            chunk_index=idx,
            content=f"{heading[-1]}\n\n{text}",
            parts=parts,
        )

    anchor = make_chunk(
        "c_18",
        18,
        "asyncio.TaskGroup is an asynchronous context manager for concurrent tasks. "
        "Tasks are scheduled using create_task() inside the context block cleanly.",
    )
    db_sibling = make_chunk(
        "c_20",
        20,
        "When the context manager exits, remaining tasks are awaited and failures grouped.",
    )

    class StubSemantic:
        def search(self, query: str, req_scope: CorpusScope, *, top_k: int = 5):
            return (SearchHit(anchor, 0.9, req_scope),)

    class StubRepo:
        def __init__(self, sib_hits):
            self.sib_hits = sib_hits
            self.calls = 0

        def keyword_search(self, req_scope: CorpusScope, query: str, top_k: int = 5):
            return (SearchHit(anchor, 0.5, req_scope),)

        def section_siblings(
            self,
            req_scope: CorpusScope,
            anchors,
            *,
            max_per_anchor: int = 3,
            max_total: int = 4,
        ):
            self.calls += 1
            return self.sib_hits

    repo = StubRepo((SearchHit(db_sibling, 1.0, scope),))
    hybrid = HybridSearch(StubSemantic(), KeywordSearch(repo))

    low_k = hybrid.search("What is asyncio.TaskGroup?", scope, top_k=2)
    assert [h.chunk.chunk_id for h in low_k.hits] == ["c_18"]
    assert repo.calls == 0

    recovered = hybrid.search("What is asyncio.TaskGroup?", scope, top_k=5)
    assert [h.chunk.chunk_id for h in recovered.hits] == ["c_18", "c_20"]
    assert repo.calls == 1

    bad_repo = StubRepo(
        (
            SearchHit(
                make_chunk("c_99", 19, "Wrong version chunk text " * 5, "3.12.16"), 1.0, wrong_scope
            ),
        )
    )
    try:
        HybridSearch(StubSemantic(), KeywordSearch(bad_repo)).search(
            "What is asyncio.TaskGroup?", scope, top_k=5
        )
    except RetrievalError:
        pass
    else:
        raise AssertionError("Expected RetrievalError on cross-version sibling")


@pytest.mark.parametrize(
    "config",
    [
        HybridConfig(),
        HybridConfig(rrf_k=1000),
        HybridConfig(rrf_k=60, semantic_weight=0.001, keyword_weight=0.001),
        HybridConfig(rrf_k=10, semantic_weight=500.0, keyword_weight=500.0),
    ],
)
def test_hybrid_rrf_reranking_is_scale_invariant_and_preserves_exact_rrf_scores(config):
    from app.database.contracts import CorpusScope, SearchHit
    from app.ingestion.chunk_models import ChunkPart, DocumentChunk

    scope = CorpusScope(
        library_name="python",
        version="3.13.18",
        corpus_id="corpus_" + "a" * 64,
        profile_id="profile_" + "1" * 64,
    )
    heading = ("Coroutines and tasks\u00b6", "Task groups\u00b6")
    term_heading = (*heading, "Terminating a task group\u00b6")
    url = "https://docs.python.org/3.13/library/asyncio-task.html"

    def make_chunk(
        cid: str, idx: int, hp: tuple[str, ...], prose: str, code: str = ""
    ) -> DocumentChunk:
        parts = [ChunkPart("heading", hp[-1], url, 0, 0, len(hp[-1]))]
        pieces = [hp[-1]]
        if prose:
            parts.append(ChunkPart("text", prose, url, 1, 0, len(prose)))
            pieces.append(prose)
        if code:
            parts.append(ChunkPart("code", code, url, 2, 0, len(code), language="python"))
            pieces.append(code)
        return DocumentChunk(
            chunk_id=cid,
            document_id="doc_asyncio",
            library_name="python",
            version="3.13.18",
            heading_path=hp,
            source_url=url,
            content_hash="h" * 64,
            chunk_index=idx,
            content="\n\n".join(pieces),
            parts=tuple(parts),
        )

    # Strong dual-branch explanatory chunk, code-heavy chunk, and weak rank-only filler.
    code_heavy = make_chunk("c_code", 27, term_heading, "Example:", "x = 1\n" * 40)
    def_chunk = make_chunk(
        "c_def",
        18,
        heading,
        "asyncio.TaskGroup is an asynchronous context manager for concurrent tasks cleanly.",
    )
    sib_db = make_chunk(
        "c_sib",
        20,
        heading,
        "The async with context manager waits for all tasks when exiting cleanly and safely.",
    )
    weak_prose = make_chunk(
        "c_weak",
        40,
        ("Coroutines and tasks\u00b6",),
        "Unrelated long explanatory paragraph appearing only low in semantic branch.",
    )
    filler_a = make_chunk("c_f1", 41, ("Other\u00b6",), "Short.")
    filler_b = make_chunk("c_f2", 42, ("Other\u00b6",), "Note.")

    semantic_hits = (
        SearchHit(code_heavy, 0.91, scope),
        SearchHit(def_chunk, 0.90, scope),
        SearchHit(filler_a, 0.70, scope),
        SearchHit(filler_b, 0.69, scope),
        SearchHit(weak_prose, 0.68, scope),
    )
    keyword_hits = (
        SearchHit(code_heavy, 0.50, scope),
        SearchHit(def_chunk, 0.50, scope),
    )

    class StubSemantic:
        def search(self, query: str, req_scope: CorpusScope, *, top_k: int = 5):
            return semantic_hits[:top_k]

    class StubRepo:
        def keyword_search(self, req_scope: CorpusScope, query: str, top_k: int = 5):
            return keyword_hits[:top_k]

        def section_siblings(self, req_scope: CorpusScope, anchors, **kwargs):
            return (SearchHit(sib_db, 0.0, req_scope),)

    hybrid = HybridSearch(StubSemantic(), KeywordSearch(StubRepo()), config=config)
    low_k = hybrid.search("What is asyncio.TaskGroup?", scope, top_k=2)
    assert low_k.algorithm == "weighted-rrf-v1"
    assert [h.chunk.chunk_id for h in low_k.hits] == ["c_code", "c_def"]

    res_ten = hybrid.search("What is asyncio.TaskGroup?", scope, top_k=10)
    ids_ten = [h.chunk.chunk_id for h in res_ten.hits]
    assert ids_ten[0] == "c_def"
    assert "c_sib" in ids_ten
    # Explanatory preference never lets single-branch rank-5 weak prose beat dual-branch code.
    assert ids_ten.index("c_code") < ids_ten.index("c_weak")

    res = hybrid.search("What is asyncio.TaskGroup?", scope, top_k=5)
    assert res.algorithm == "weighted-rrf-section-v1"
    ids = [h.chunk.chunk_id for h in res.hits]
    assert ids[0] == "c_def"
    assert "c_sib" in ids
    assert "c_code" in ids and "c_weak" not in ids

    # Exact RRF fusion scores are preserved untouched (not overwritten or fabricated).
    expected_rrf = {
        h.chunk.chunk_id: h.rrf_score
        for h in reciprocal_rank_fusion(semantic_hits, keyword_hits, scope, config, top_k=10).hits
    }
    by_id = {h.chunk.chunk_id: h for h in res.hits}
    assert by_id["c_def"].rrf_score == pytest.approx(expected_rrf["c_def"])
    assert by_id["c_code"].rrf_score == pytest.approx(expected_rrf["c_code"])
    assert by_id["c_sib"].rrf_score == 0.0
    assert by_id["c_sib"].semantic_rank is None and by_id["c_sib"].keyword_rank is None


def test_hybrid_heading_token_matching_rejects_substrings_and_matches_camelcase():
    from app.database.contracts import CorpusScope, SearchHit
    from app.ingestion.chunk_models import ChunkPart, DocumentChunk

    scope = CorpusScope(
        library_name="python",
        version="3.13.18",
        corpus_id="corpus_" + "a" * 64,
        profile_id="profile_" + "1" * 64,
    )
    url = "https://docs.python.org/3.13/library/asyncio-task.html"

    def make_chunk(cid: str, idx: int, heading_title: str, body: str) -> DocumentChunk:
        hp = ("Guide\u00b6", heading_title)
        return DocumentChunk(
            chunk_id=cid,
            document_id=f"doc_{cid}",
            library_name="python",
            version="3.13.18",
            heading_path=hp,
            source_url=url,
            content_hash="h" * 64,
            chunk_index=idx,
            content=f"{heading_title}\n\n{body}",
            parts=(
                ChunkPart("heading", heading_title, url, 0, 0, len(heading_title)),
                ChunkPart("text", body, url, 1, 0, len(body)),
            ),
        )

    def make_stubs(hit_chunk: DocumentChunk):
        class _Sem:
            def search(self, q: str, req_scope: CorpusScope, *, top_k: int = 5):
                return (SearchHit(hit_chunk, 0.9, req_scope),)

        class _Repo:
            def __init__(self) -> None:
                self.calls = 0

            def keyword_search(self, req_scope: CorpusScope, q: str, top_k: int = 5):
                return (SearchHit(hit_chunk, 0.5, req_scope),)

            def section_siblings(self, req_scope: CorpusScope, anchors, **kwargs):
                self.calls += 1
                return ()

        return _Sem(), _Repo()

    false_cases = [
        ("How do tasks schedule?", "Multitasking\u00b6"),
        ("How to run commands?", "Truncate\u00b6"),
        ("How to wait safely?", "Awaitables\u00b6"),
    ]
    for query, title in false_cases:
        chunk = make_chunk(
            "c_neg",
            1,
            title,
            "Explanatory prose discussing concepts safely with sufficient character length "
            "to qualify as an explanatory passage.",
        )
        sem_stub, repo = make_stubs(chunk)
        HybridSearch(sem_stub, KeywordSearch(repo)).search(query, scope, top_k=5)
        assert repo.calls == 0, f"False substring match for query={query!r} on heading={title!r}"

    # Positive CamelCase identifier match on TaskGroup -> "Task groups¶" and "TaskGroup API¶".
    for title in ("Task groups\u00b6", "TaskGroup API\u00b6"):
        anchor = make_chunk(
            "c_pos",
            1,
            title,
            "asyncio.TaskGroup is an asynchronous context manager for running concurrent tasks.",
        )
        pos_sem, pos_repo = make_stubs(anchor)
        HybridSearch(pos_sem, KeywordSearch(pos_repo)).search(
            "What is asyncio.TaskGroup?", scope, top_k=5
        )
        assert pos_repo.calls == 1
