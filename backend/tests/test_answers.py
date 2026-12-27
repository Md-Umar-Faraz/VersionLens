import asyncio
import json
from dataclasses import replace

import pytest
from embedding_support import make_chunks
from generation_support import CHUNK, SCOPE, FakeGenerator, retrieval, retriever, supported
from pydantic import ValidationError

from app.api.dependencies import AnswerRuntime
from app.core.config import Settings
from app.retrieval.models import RetrievalError
from app.services.answers import AnswerService
from app.services.generation.errors import (
    AnswerBusy,
    GenerationTimeout,
    GenerationUnavailable,
    InvalidGeneration,
)
from app.services.generation.models import GenerationConfig

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def test_answer_propagation_and_server_owned_citation_provenance():
    search, provider = retriever(), FakeGenerator()
    answer = await AnswerService(search, provider, GenerationConfig()).answer("How?", SCOPE)
    search.search.assert_called_once_with("How?", SCOPE, top_k=10)
    assert answer.status == "answered" and answer.scope == SCOPE
    citation = answer.citations[0]
    assert citation.chunk == CHUNK and citation.scope == SCOPE and citation.evidence_id == "E1"
    assert answer.answer.endswith("[E1]") and answer.claims[0].supports[0].quote == CHUNK.content
    assert not hasattr(answer.generation, "content")  # No unchecked model payload is exposed.
    assert answer.selected_chunk_ids == (CHUNK.chunk_id,)


async def test_no_evidence_abstains_without_generation():
    generator = FakeGenerator()
    answer = await AnswerService(retriever(retrieval([])), generator, GenerationConfig()).answer(
        "How?", SCOPE
    )
    assert answer.status == "insufficient_evidence" and answer.reason == "no_matches"
    assert not generator.calls and not answer.citations and answer.generation is None


@pytest.mark.parametrize("legacy_only", [False, True])
async def test_legacy_claim_text_is_forbidden_even_when_equal_to_quote(legacy_only):
    value = supported()
    claim = value["claims"][0]
    claim["text"] = claim["quote"]
    if legacy_only:
        claim["supports"] = [
            {"evidence_id": claim.pop("evidence_ids")[0], "quote": claim.pop("quote")}
        ]
    with pytest.raises(InvalidGeneration) as caught:
        await AnswerService(retriever(), FakeGenerator(value), GenerationConfig()).answer(
            "q", SCOPE
        )
    assert isinstance(caught.value.__cause__, ValidationError)
    assert any(
        e["type"] == "extra_forbidden" and e["loc"] == ("claims", 0, "text")
        for e in caught.value.__cause__.errors(include_input=False)
    )


@pytest.mark.parametrize("second", ["valid", "unknown", "missing_quote"])
async def test_every_evidence_id_must_support_same_quote(second):
    quote = "The Task resumes when the Future is done."
    chunks = [
        make_chunks("First. " + quote)[0],
        make_chunks("Second. " + ("A different sentence." if second == "missing_quote" else quote))[
            0
        ],
    ]
    ids = ["E1", "E9" if second == "unknown" else "E2"]
    value = supported()
    value["claims"] = [
        {"quote": "First.", "evidence_ids": ["E1"]},
        {"quote": quote, "evidence_ids": ids},
    ]
    service = AnswerService(retriever(retrieval(chunks)), FakeGenerator(value), GenerationConfig())
    if second != "valid":
        with pytest.raises(InvalidGeneration) as caught:
            await service.answer("q", SCOPE)
        assert str(caught.value.__cause__) == (
            "Unknown evidence ID"
            if second == "unknown"
            else "Quote is not an exact substring of referenced evidence content"
        )
    else:
        result = await service.answer("q", SCOPE)
        assert result.claims[1].text == quote
        assert [(s.evidence_id, s.quote) for s in result.claims[1].supports] == [
            ("E1", quote),
            ("E2", quote),
        ]
        assert [c.chunk for c in result.citations] == chunks
        assert [c.evidence_id for c in result.citations] == ids
        assert all(c.scope == SCOPE for c in result.citations)


@pytest.mark.parametrize("kind", ["exact", "unknown_id", "changed_whitespace"])
async def test_evidence_validation_reasons_and_exact_substring(kind):
    value = supported()
    support = value["claims"][0]
    support["quote"] = "asyncio.create_task to schedule a coroutine"
    if kind == "unknown_id":
        support["evidence_ids"] = ["E9"]
        message = "Unknown evidence ID"
    elif kind == "changed_whitespace":
        support["quote"] = support["quote"].replace(" ", "  ")
        message = "Quote is not an exact substring of referenced evidence content"
    service = AnswerService(retriever(), FakeGenerator(value), GenerationConfig())
    if kind == "exact":
        result = await service.answer("q", SCOPE)
        assert result.status == "answered"
        assert result.claims[0].supports[0].quote == support["quote"]
        assert result.citations[0].chunk == CHUNK
    else:
        with pytest.raises(InvalidGeneration) as caught:
            await service.answer("q", SCOPE)
        assert type(caught.value.__cause__) is ValueError
        assert str(caught.value.__cause__) == message


async def test_model_abstention_and_partial_supported_answer():
    generator = FakeGenerator(
        {
            "status": "insufficient_evidence",
            "claims": [],
            "unanswered": ["No documented timeout behavior."],
        }
    )
    service = AnswerService(retriever(), generator, GenerationConfig())
    answer = await service.answer("Timeout?", SCOPE)
    assert answer.reason == "model_abstained" and not answer.claims and not answer.citations
    generator.value = supported() | {"unanswered": ["Cancellation semantics are not supplied."]}
    answer = await service.answer("How and cancellation?", SCOPE)
    assert answer.status == "answered" and len(answer.unanswered) == 1


@pytest.mark.parametrize(
    "kind",
    [
        "unknown_id",
        "fake_quote",
        "no_support",
        "empty_claims",
        "abstain_with_claims",
        "extra",
        "blank",
        "no_reason",
    ],
)
async def test_invalid_model_claims_fail_without_partial_answer(kind):
    value = supported()
    if kind == "unknown_id":
        value["claims"][0]["evidence_ids"] = ["E9"]
    elif kind == "fake_quote":
        value["claims"][0]["quote"] = "Invented API guarantee"
    elif kind == "no_support":
        value["claims"][0]["evidence_ids"] = []
    elif kind == "empty_claims":
        value["claims"] = []
    elif kind == "abstain_with_claims":
        value["status"] = "insufficient_evidence"
    elif kind == "extra":
        value["url"] = "https://invented.example"
    elif kind == "blank":
        value["claims"][0]["quote"] = " "
    else:
        value = {"status": "insufficient_evidence", "claims": [], "unanswered": []}
    with pytest.raises(InvalidGeneration) as caught:
        await AnswerService(retriever(), FakeGenerator(value), GenerationConfig()).answer(
            "q", SCOPE
        )
    cause = caught.value.__cause__
    if kind in {"unknown_id", "fake_quote"}:
        assert type(cause) is ValueError
        assert (
            str(cause)
            == {
                "unknown_id": "Unknown evidence ID",
                "fake_quote": "Quote is not an exact substring of referenced evidence content",
            }[kind]
        )
    else:
        assert isinstance(cause, ValidationError)
        (failure,) = cause.errors(include_input=False)
        if kind == "no_support":
            assert (failure["type"], failure["loc"]) == ("too_short", ("claims", 0, "evidence_ids"))
        elif kind == "extra":
            assert (failure["type"], failure["loc"]) == ("extra_forbidden", ("url",))
        else:
            assert (failure["type"], failure["loc"]) == ("value_error", ())
            assert (
                str(failure["ctx"]["error"])
                == {
                    "empty_claims": "Answered results need claims; abstentions must have none",
                    "abstain_with_claims": (
                        "Answered results need claims; abstentions must have none"
                    ),
                    "blank": "Claims and supporting excerpts cannot be blank",
                    "no_reason": "Abstentions must identify what cannot be answered",
                }[kind]
            )


@pytest.mark.parametrize(
    "error",
    [GenerationTimeout("timeout"), GenerationUnavailable("missing"), InvalidGeneration("bad JSON")],
)
async def test_provider_failure_is_not_abstention_or_fallback(error):
    provider = FakeGenerator(error=error)
    with pytest.raises(type(error)):
        await AnswerService(retriever(), provider, GenerationConfig()).answer("q", SCOPE)
    assert len(provider.calls) == 1


async def test_retrieval_failure_never_calls_generation():
    search, provider = retriever(), FakeGenerator()
    search.search.side_effect = RetrievalError("branch failed")
    with pytest.raises(RetrievalError):
        await AnswerService(search, provider, GenerationConfig()).answer("q", SCOPE)
    assert not provider.calls


async def test_wrong_provider_model_rejected():
    class WrongModel(FakeGenerator):
        async def generate(self, request):
            return replace(await super().generate(request), model="other:1")

    with pytest.raises(InvalidGeneration):
        await AnswerService(retriever(), WrongModel(), GenerationConfig()).answer("q", SCOPE)


async def test_runtime_cancellation_keeps_admission_closed_until_worker_finishes():
    started, release = asyncio.Event(), asyncio.Event()

    class SlowGenerator(FakeGenerator):
        async def generate(self, request):
            started.set()
            await release.wait()
            return await super().generate(request)

    service = AnswerService(retriever(), SlowGenerator(), GenerationConfig())
    runtime = AnswerRuntime(Settings(_env_file=None), lambda: service)
    waiter = asyncio.create_task(runtime.answer("q", SCOPE))
    await started.wait()
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    with pytest.raises(AnswerBusy):
        await runtime.answer("q", SCOPE)
    release.set()
    await runtime.close()
    assert runtime.active is None


async def test_runtime_builds_once_and_missing_config_is_explicit():
    from unittest.mock import Mock

    factory = Mock(return_value=AnswerService(retriever(), FakeGenerator(), GenerationConfig()))
    runtime = AnswerRuntime(Settings(_env_file=None), factory)
    assert not factory.called
    await runtime.answer("q", SCOPE)
    await runtime.answer("q", SCOPE)
    factory.assert_called_once()
    await runtime.close()
    with pytest.raises(GenerationUnavailable):
        await AnswerRuntime(Settings(_env_file=None)).answer("q", SCOPE)


async def test_offline_indexing_hybrid_answer_integration_preserves_version_and_cache():
    from unittest.mock import Mock

    from embedding_support import FakeProvider, MemoryRepository, make_chunks

    from app.database.contracts import SearchHit
    from app.retrieval import HybridSearch, KeywordSearch, SemanticSearch
    from app.services.indexing import IndexingService

    embeddings, repository = FakeProvider(), MemoryRepository()
    indexing = IndexingService(embeddings, repository)
    scope = indexing.index([CHUNK], revision="answer-test")
    other_chunks = make_chunks("Use asyncio.create_task with different guarantees.", version="2.0")
    indexing.index(other_chunks, revision="answer-test")
    initial_vectors, initial_plans = dict(repository.vectors), dict(repository.plans)
    keyword_repository = Mock()
    keyword_repository.keyword_search.return_value = (SearchHit(CHUNK, 1.0, scope),)
    hybrid = HybridSearch(SemanticSearch(embeddings, repository), KeywordSearch(keyword_repository))
    answer = await AnswerService(hybrid, FakeGenerator(), GenerationConfig()).answer(
        "asyncio", scope
    )
    assert answer.citations[0].chunk == CHUNK
    assert answer.citations[0].scope == scope
    assert all(c.chunk.version == "1.0" for c in answer.citations)
    keyword_repository.keyword_search.assert_called_once_with(scope, "asyncio", 50)
    assert embeddings.preflights[-1] == ("asyncio",)
    assert repository.vectors == initial_vectors and repository.plans == initial_plans


@pytest.mark.parametrize(
    "content,cause_type,detail",
    [
        ("not JSON", json.JSONDecodeError, "Expecting value"),
        (
            '{"status":"answered","status":"insufficient_evidence"}',
            ValueError,
            "Duplicate JSON key",
        ),
        ('{"status":NaN}', ValueError, "Nonfinite JSON number"),
        ('"not an object"', ValidationError, "model_type"),
    ],
)
async def test_malformed_generation_payload(content, cause_type, detail):
    class RawProvider(FakeGenerator):
        async def generate(self, request):
            return replace(await super().generate(request), content=content)

    with pytest.raises(InvalidGeneration) as caught:
        await AnswerService(retriever(), RawProvider(), GenerationConfig()).answer("q", SCOPE)
    cause = caught.value.__cause__
    assert type(cause) is cause_type
    if isinstance(cause, ValidationError):
        (failure,) = cause.errors(include_input=False)
        assert (failure["type"], failure["loc"]) == (detail, ())
    elif isinstance(cause, json.JSONDecodeError):
        assert cause.msg == detail
    else:
        assert str(cause) == detail


@pytest.mark.parametrize("text", ["Unsupported label [E99]", "bad\x00text", "bad\ud800text"])
async def test_generated_prose_cannot_hide_invalid_labels_or_unicode(text):
    value = supported()
    value["claims"][0]["quote"] = text
    with pytest.raises(InvalidGeneration) as caught:
        await AnswerService(retriever(), FakeGenerator(value), GenerationConfig()).answer(
            "q", SCOPE
        )
    cause = caught.value.__cause__
    if "\ud800" in text:
        assert type(cause) is UnicodeEncodeError
    else:
        assert isinstance(cause, ValidationError)
        (failure,) = cause.errors(include_input=False)
        assert (failure["type"], failure["loc"]) == ("value_error", ())
        assert str(failure["ctx"]["error"]) == (
            "Generated text contains binary controls"
            if "\x00" in text
            else "Citation labels belong in supports, not generated prose"
        )


async def test_unexpected_provider_exception_is_explicit_generation_failure():
    from app.services.generation.errors import GenerationError

    provider = FakeGenerator(error=RuntimeError("private provider details"))
    with pytest.raises(GenerationError, match="Local generation provider failed"):
        await AnswerService(retriever(), provider, GenerationConfig()).answer("q", SCOPE)


async def test_all_oversized_evidence_abstains_without_generation():
    import hashlib

    text = "code " * 1500
    part = replace(CHUNK.parts[0], text=text, end_char=len(text), kind="code")
    huge = replace(
        CHUNK, content=text, parts=(part,), content_hash=hashlib.sha256(text.encode()).hexdigest()
    )
    provider = FakeGenerator()
    answer = await AnswerService(retriever(retrieval([huge])), provider, GenerationConfig()).answer(
        "q", SCOPE
    )
    assert answer.reason == "context_budget" and answer.status == "insufficient_evidence"
    assert answer.omitted[0].chunk_id == huge.chunk_id and not provider.calls


async def test_answer_evidence_tampering_is_rejected_before_generation():
    from generation_support import changed_scope

    provider = FakeGenerator()
    with pytest.raises(RetrievalError):
        await AnswerService(
            retriever(retrieval(scope=changed_scope(version="2.0"))), provider, GenerationConfig()
        ).answer("q", SCOPE)
    assert not provider.calls


async def test_quote_edits_and_multiline_code_flattening_rejected_while_verbatim_passes():
    from app.services.generation.diagnostics import log_generation_failure

    prose_chunk = make_chunks(
        "Instead, by using asyncio.to_thread(), we run blocking code in a separate thread."
    )[0]
    edited = supported()
    edited["claims"][0]["quote"] = (
        "By using asyncio.to_thread(), we run blocking code in a separate thread."
    )
    with pytest.raises(InvalidGeneration) as caught_edit:
        await AnswerService(
            retriever(retrieval([prose_chunk])), FakeGenerator(edited), GenerationConfig()
        ).answer("to_thread?", SCOPE)
    assert str(caught_edit.value.__cause__) == (
        "Quote is not an exact substring of referenced evidence content"
    )
    log_generation_failure(caught_edit.value)

    shield_text = (
        "The statement:\n\n"
        "task = asyncio.create_task(something())\n"
        "res = await shield(task)\n\n\n"
        "is equivalent to:\n\n"
        "res = await something()"
    )
    shield_chunk = make_chunks(shield_text)[0]
    flattened = supported()
    flattened["claims"][0]["quote"] = (
        "The statement: task = asyncio.create_task(something()) "
        "res = await shield(task) is equivalent to: res = await something()"
    )
    with pytest.raises(InvalidGeneration) as caught_ws:
        await AnswerService(
            retriever(retrieval([shield_chunk])), FakeGenerator(flattened), GenerationConfig()
        ).answer("shield?", SCOPE)
    assert caught_ws.value.__cause__.quote_mismatch.safe_record()["category"] == (
        "whitespace_or_newline_difference"
    )

    exact = supported()
    exact["claims"][0]["quote"] = shield_text
    result = await AnswerService(
        retriever(retrieval([shield_chunk])), FakeGenerator(exact), GenerationConfig()
    ).answer("shield?", SCOPE)
    assert result.status == "answered"
    assert result.claims[0].text == shield_text
    assert result.citations[0].chunk.document_id == shield_chunk.document_id
    assert result.citations[0].chunk.source_url == shield_chunk.source_url


async def test_validation_retry_recovers_verbatim_quote_and_still_rejects_persistent_edits():
    from app.services.generation.models import GenerationResult, compact_json

    chunk = make_chunks(
        "Instead, by using asyncio.to_thread(), we can run it in a separate thread."
    )[0]
    first_bad = {
        "status": "answered",
        "claims": [
            {
                "quote": "By using asyncio.to_thread(), we can run it in a separate thread.",
                "evidence_ids": ["E1"],
            }
        ],
        "unanswered": [],
    }
    second_good = {
        "status": "answered",
        "claims": [
            {
                "quote": (
                    "Instead, by using asyncio.to_thread(), we can run it in a separate thread."
                ),
                "evidence_ids": ["E1"],
            }
        ],
        "unanswered": [],
    }

    class SequenceGenerator:
        def __init__(self, payloads):
            self.payloads = list(payloads)
            self.calls = []

        async def generate(self, request):
            self.calls.append(request)
            return GenerationResult(
                compact_json(self.payloads.pop(0)), "qwen3:4b", "a" * 64, 120, 40
            )

    cfg = GenerationConfig(validation_retries=1, premise_guard=True)
    gen_ok = SequenceGenerator([first_bad, second_good])
    ans = await AnswerService(retriever(retrieval([chunk])), gen_ok, cfg).answer(
        "How does asyncio.to_thread work?", SCOPE
    )
    assert ans.status == "answered"
    assert len(gen_ok.calls) == 2
    assert "RETRY FIX:" in gen_ok.calls[1].system
    assert json.loads(gen_ok.calls[1].user)["retry_note"]
    assert gen_ok.calls[1].budget_units <= cfg.input_budget
    assert ans.citations[0].chunk.chunk_id == chunk.chunk_id

    gen_fail = SequenceGenerator([first_bad, first_bad])
    with pytest.raises(InvalidGeneration):
        await AnswerService(retriever(retrieval([chunk])), gen_fail, cfg).answer(
            "How does asyncio.to_thread work?", SCOPE
        )
    assert len(gen_fail.calls) == 2


async def test_premise_guard_targets_cross_version_and_release_origin_questions():
    chunk = make_chunks("asyncio.as_completed() returns an iterator of coroutines.")[0]
    abstain = {
        "status": "insufficient_evidence",
        "claims": [],
        "unanswered": ["Async iterator support from Python 3.13 is not documented in 1.0."],
    }

    cross = FakeGenerator(abstain)
    cfg = GenerationConfig(validation_retries=1, premise_guard=True)
    ans = await AnswerService(retriever(retrieval([chunk])), cross, cfg).answer(
        "Does asyncio.as_completed support async iteration added in 3.13?", SCOPE
    )
    assert ans.status == "insufficient_evidence"
    assert "Version-premise verification:" in cross.calls[0].system
    assert cross.calls[0].budget_units <= cfg.input_budget

    same_ver = FakeGenerator(abstain)
    await AnswerService(retriever(retrieval([chunk])), same_ver, cfg).answer(
        "What does asyncio.as_completed return in 1.0?", SCOPE
    )
    assert "Version-premise verification:" not in same_ver.calls[0].system

    origin_false = FakeGenerator(
        {
            "status": "insufficient_evidence",
            "claims": [],
            "unanswered": ["eager_start was not introduced in Python 3.11 in this corpus."],
        }
    )
    ans_origin = await AnswerService(retriever(retrieval([chunk])), origin_false, cfg).answer(
        "Was eager_start introduced in Python 3.11?", SCOPE
    )
    assert ans_origin.status == "insufficient_evidence"
    assert "Version-premise verification:" in origin_false.calls[0].system

    diff_chunk = make_chunks("Changed in version 3.12: Added the eager_start parameter.")[0]
    diff_ok = FakeGenerator(
        {
            "status": "answered",
            "claims": [
                {
                    "quote": "Changed in version 3.12: Added the eager_start parameter.",
                    "evidence_ids": ["E1"],
                }
            ],
            "unanswered": [],
        }
    )
    ans_diff = await AnswerService(retriever(retrieval([diff_chunk])), diff_ok, cfg).answer(
        "Was eager_start added in Python 3.12?", SCOPE
    )
    assert ans_diff.status == "answered"
    assert "Version-premise verification:" in diff_ok.calls[0].system
    assert ans_diff.citations[0].scope == SCOPE
