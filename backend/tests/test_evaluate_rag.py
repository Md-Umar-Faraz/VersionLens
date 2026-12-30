"""Unit tests for Phase 6.5 evaluation metrics, gating, summaries, and config validators."""

import importlib.util
import json
from hashlib import sha256
from pathlib import Path
from types import ModuleType

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.database.contracts import CorpusScope
from app.ingestion.chunk_models import ChunkPart, DocumentChunk
from app.retrieval.models import HybridHit
from app.retrieval.passages import Passage
from app.services.answers import AnswerResult, Citation
from app.services.generation.models import Claim, Support

ROOT = Path(__file__).resolve().parents[2]


def _load_eval_module() -> ModuleType:
    path = ROOT / "scripts" / "evaluate_rag.py"
    spec = importlib.util.spec_from_file_location("evaluate_rag", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_scope(version: str = "3.13.18") -> CorpusScope:
    return CorpusScope(
        library_name="python",
        version=version,
        corpus_id="corpus_" + "a" * 64,
        profile_id="profile_" + "b" * 64,
    )


def _make_chunk(
    text: str,
    *,
    idx: int = 0,
    version: str = "3.13.18",
    url: str = "https://docs.python.org/3.13/library/asyncio-task.html",
    overlap_prefix: str = "",
) -> DocumentChunk:
    parts = []
    if overlap_prefix:
        parts.append(
            ChunkPart(
                "text", overlap_prefix, url, idx + 99, 0, len(overlap_prefix), is_overlap=True
            )
        )
        content = f"{overlap_prefix}\n\n{text}"
        parts.append(ChunkPart("text", text, url, idx + 100, 0, len(text)))
    else:
        content = f"Task groups\n\n{text}"
        parts.append(ChunkPart("heading", "Task groups", url, idx * 10, 0, 11))
        parts.append(ChunkPart("text", text, url, idx * 10 + 1, 0, len(text)))
    return DocumentChunk(
        chunk_id="chunk_" + sha256(f"{idx}:{content}".encode()).hexdigest(),
        document_id="doc_" + "2" * 64,
        library_name="python",
        version=version,
        heading_path=("Task groups",),
        source_url=url,
        content_hash=sha256(content.encode("utf-8")).hexdigest(),
        chunk_index=idx,
        content=content,
        parts=tuple(parts),
    )


def test_aspect_coverage_and_citation_gating():
    eval_mod = _load_eval_module()
    scope = _make_scope("3.13.18")
    aspects = [
        ["asynchronous context manager"],
        ["create_task"],
        ["waits for", "awaited"],
        ["remaining tasks in the group are cancelled", "ExceptionGroup"],
    ]

    assert eval_mod.compute_aspect_coverage(["anything"], None) is None
    assert eval_mod.compute_aspect_coverage(["anything"], []) is None
    assert eval_mod.compute_aspect_coverage([], aspects) == 0.0

    # One trivial claim never gets full completeness credit.
    terse_score = eval_mod.score_answer_aspects(
        "answered",
        True,
        ["An asynchronous context manager holding a group of tasks."],
        aspects,
    )
    assert terse_score == 0.25 and terse_score < 1.0

    complete_claims = [
        "An asynchronous context manager holding a group of tasks.",
        "Tasks can be added using create_task().",
        "All tasks are awaited when the context manager exits.",
        "When one task fails, the remaining tasks in the group are cancelled cleanly.",
    ]
    assert eval_mod.score_answer_aspects("answered", True, complete_claims, aspects) == 1.0

    # Invalid citations or insufficient_evidence must score 0.0 even if text mentions phrases.
    assert eval_mod.score_answer_aspects("answered", False, complete_claims, aspects) == 0.0
    assert (
        eval_mod.score_answer_aspects("insufficient_evidence", True, complete_claims, aspects)
        == 0.0
    )
    assert eval_mod.score_answer_aspects("answered", True, complete_claims, None) is None

    chunk_ok = _make_chunk(complete_claims[0], idx=18)
    valid_answer = AnswerResult(
        "answered",
        scope,
        complete_claims[0],
        (
            Claim(
                text=complete_claims[0],
                supports=[Support(evidence_id="E1", quote=complete_claims[0])],
            ),
        ),
        (Citation("E1", scope, chunk_ok, 1, 0.03),),
        (),
        "supported_claims",
        (chunk_ok.chunk_id,),
        (),
        None,
        500,
    )
    assert (
        eval_mod.validate_answer_citations(valid_answer, scope, "https://docs.python.org/3.13/")
        is True
    )
    assert (
        eval_mod.validate_answer_citations(valid_answer, scope, "https://docs.python.org/3.12/")
        is False
    )

    bad_quote_answer = AnswerResult(
        "answered",
        scope,
        "Unverified quote",
        (Claim(text="Unverified", supports=[Support(evidence_id="E1", quote="NOT IN CHUNK")]),),
        (Citation("E1", scope, chunk_ok, 1, 0.03),),
        (),
        "supported_claims",
        (chunk_ok.chunk_id,),
        (),
        None,
        500,
    )
    assert (
        eval_mod.validate_answer_citations(bad_quote_answer, scope, "https://docs.python.org/3.13/")
        is False
    )


def test_truncation_ratio_checks_parent_presence_for_overlap():
    eval_mod = _load_eval_module()
    assert eval_mod.compute_truncation_ratio([]) == 0.0

    scope = _make_scope("3.13.18")
    url = "https://docs.python.org/3.13/library/asyncio-task.html"
    body_20 = "The async with statement waits for all tasks cleanly."
    overlap_prefix = body_20[-24:]
    c20 = DocumentChunk(
        chunk_id="chunk_" + "a" * 64,
        document_id="doc_" + "2" * 64,
        library_name="python",
        version="3.13.18",
        heading_path=("Task groups",),
        source_url=url,
        content_hash=sha256(body_20.encode()).hexdigest(),
        chunk_index=20,
        content=body_20,
        parts=(ChunkPart("text", body_20, url, 89, 0, len(body_20)),),
    )
    body_21 = "Remaining tasks in the group are cancelled on error."
    c21_content = f"{overlap_prefix}\n\n{body_21}"
    c21 = DocumentChunk(
        chunk_id="chunk_" + sha256(c21_content.encode()).hexdigest(),
        document_id="doc_" + "2" * 64,
        library_name="python",
        version="3.13.18",
        heading_path=("Task groups",),
        source_url=url,
        content_hash=sha256(c21_content.encode("utf-8")).hexdigest(),
        chunk_index=21,
        content=c21_content,
        parts=(
            ChunkPart(
                "text",
                overlap_prefix,
                url,
                89,
                len(body_20) - len(overlap_prefix),
                len(body_20),
                is_overlap=True,
            ),
            ChunkPart("text", body_21, url, 90, 0, len(body_21)),
        ),
    )
    hit20 = HybridHit(c20, 1, 0.03, 1, 1, 0.9, 0.5)
    hit21 = HybridHit(c21, 2, 0.02, 2, None, 0.8, None)

    ev20_whole = type(
        "Ev", (), {"hit": hit20, "passage": Passage(hit20, scope, 0, len(body_20), body_20)}
    )()
    trim_start = len(overlap_prefix) + 2
    ev21_trimmed = type(
        "Ev",
        (),
        {"hit": hit21, "passage": Passage(hit21, scope, trim_start, len(c21.content), body_21)},
    )()

    # Parent selected -> overlap-deduped continuation is untruncated (0.0).
    assert eval_mod.compute_truncation_ratio([ev20_whole, ev21_trimmed]) == 0.0
    # Parent omitted -> trimmed continuation accurately counts as truncated (1.0).
    assert eval_mod.compute_truncation_ratio([ev21_trimmed]) == 1.0


def test_summarize_results_separates_truncation_and_reports_per_case_gaps():
    eval_mod = _load_eval_module()
    settings = eval_mod.build_eval_settings(Settings(_env_file=None), provider="openrouter")

    rows = [
        {
            "id": "ans_full",
            "expected_status": "answered",
            "observed_status": "answered",
            "evidence_count": 4,
            "evidence_truncated_count": 0,
            "evidence_truncation_ratio": 0.0,
            "wrong_version_hits": 0,
            "recall_at_5": True,
            "recall_at_10": True,
            "mrr": 1.0,
            "selected_relevant": True,
            "retrieved_aspect_coverage": 1.0,
            "answer_aspect_coverage": 1.0,
            "citations_valid": True,
            "actual_model": "free/model-a",
            "elapsed_s": 0.5,
        },
        {
            "id": "ans_partial",
            "expected_status": "answered",
            "observed_status": "answered",
            "evidence_count": 4,
            "evidence_truncated_count": 1,
            "evidence_truncation_ratio": 0.25,
            "wrong_version_hits": 0,
            "recall_at_5": True,
            "recall_at_10": True,
            "mrr": 0.5,
            "selected_relevant": True,
            "retrieved_aspect_coverage": 0.5,
            "answer_aspect_coverage": 0.25,
            "citations_valid": True,
            "actual_model": "free/model-a",
            "elapsed_s": 0.7,
        },
        {
            "id": "unsup_1",
            "expected_status": "insufficient_evidence",
            "observed_status": "insufficient_evidence",
            "evidence_count": 2,
            "evidence_truncated_count": 2,
            "evidence_truncation_ratio": 1.0,
            "wrong_version_hits": 0,
            "recall_at_5": None,
            "recall_at_10": None,
            "mrr": None,
            "selected_relevant": None,
            "retrieved_aspect_coverage": None,
            "answer_aspect_coverage": None,
            "citations_valid": True,
            "actual_model": "free/model-a",
            "elapsed_s": 0.3,
        },
    ]

    summary = eval_mod.summarize_results(
        rows,
        settings=settings,
        retrieval_only=False,
        isolated_clean_parse=False,
        corpus_set="clean",
        keep_alive=120,
        total_elapsed=1.5,
    )
    rm = summary["retrieval_metrics"]
    gm = summary["generation_metrics"]
    assert rm["retrieved_aspect_case_count"] == 2
    assert rm["retrieved_aspect_coverage"] == 0.75
    assert rm["retrieved_aspect_full_pass_rate"] == 0.5
    assert rm["retrieved_aspect_min_coverage"] == 0.5
    # Unanswerable 2/2 truncation must not inflate answerable ratio (1 / 8 = 0.125).
    assert rm["answerable_evidence_truncation_ratio"] == 0.125
    assert rm["unanswerable_evidence_truncation_ratio"] == 1.0
    assert gm["answer_aspect_case_count"] == 2
    assert gm["answer_aspect_coverage"] == 0.625
    assert gm["answer_aspect_full_pass_rate"] == 0.5
    assert gm["answer_aspect_min_coverage"] == 0.25
    assert len(summary["per_case_aspect_metrics"]) == 2

    ret_only = eval_mod.summarize_results(
        rows,
        settings=settings,
        retrieval_only=True,
        isolated_clean_parse=False,
        corpus_set="clean",
        keep_alive=120,
        total_elapsed=1.5,
    )
    assert ret_only["generation_metrics"]["mode"] == "retrieval_only"
    assert ret_only["generation_metrics"]["answer_aspect_coverage"] is None
    assert ret_only["generation_metrics"]["answer_aspect_case_count"] is None


def test_build_eval_settings_enforces_pydantic_validation():
    eval_mod = _load_eval_module()
    base = Settings(_env_file=None)

    openrouter_default = eval_mod.build_eval_settings(base, provider="openrouter")
    assert openrouter_default.generation.context_tokens == 8192
    assert openrouter_default.generation.input_budget == 6912

    explicit_4096 = eval_mod.build_eval_settings(base, provider="openrouter", context_tokens=4096)
    assert explicit_4096.generation.context_tokens == 4096
    assert explicit_4096.generation.input_budget == 2816

    for bad_ctx in (1024, 99999):
        with pytest.raises(ValidationError):
            eval_mod.build_eval_settings(base, provider="openrouter", context_tokens=bad_ctx)

    for bad_out in (64, 4096):
        with pytest.raises(ValidationError):
            eval_mod.build_eval_settings(base, provider="openrouter", output_tokens=bad_out)

    prod_base = Settings(
        _env_file=None,
        environment="production",
        database_url="postgresql+psycopg://versionlens_app:pw@db.example:5432/versionlens",
        cors_origins=["https://web.example.com"],
    )
    prod_eval = eval_mod.build_eval_settings(prod_base, provider="openrouter")
    assert prod_eval.generation.context_tokens == 8192
    assert prod_eval.generation.timeout_seconds == 50
    assert prod_eval.generation.validation_retries == 0

    cases = json.loads((ROOT / "scripts" / "rag_eval_set.json").read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in cases}
    assert len(cases) == 33
    assert "py313_13_taskgroup_concurrency" in by_id
    assert len(by_id["py313_13_taskgroup_concurrency"]["expected_answer_aspects"]) == 4
