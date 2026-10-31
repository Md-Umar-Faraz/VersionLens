import asyncio
from dataclasses import replace

import pytest
from generation_support import CHUNK, SCOPE, FakeGenerator, retrieval, retriever, supported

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
        value["claims"][0]["supports"][0]["evidence_id"] = "E9"
    elif kind == "fake_quote":
        value["claims"][0]["supports"][0]["quote"] = "Invented API guarantee"
    elif kind == "no_support":
        value["claims"][0]["supports"] = []
    elif kind == "empty_claims":
        value["claims"] = []
    elif kind == "abstain_with_claims":
        value["status"] = "insufficient_evidence"
    elif kind == "extra":
        value["url"] = "https://invented.example"
    elif kind == "blank":
        value["claims"][0]["text"] = " "
    else:
        value = {"status": "insufficient_evidence", "claims": [], "unanswered": []}
    with pytest.raises(InvalidGeneration):
        await AnswerService(retriever(), FakeGenerator(value), GenerationConfig()).answer(
            "q", SCOPE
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
    "content",
    [
        "not JSON",
        '{"status":"answered","status":"insufficient_evidence"}',
        '{"status":NaN}',
        '"not an object"',
    ],
)
async def test_malformed_generation_payload(content):
    class RawProvider(FakeGenerator):
        async def generate(self, request):
            return replace(await super().generate(request), content=content)

    with pytest.raises(InvalidGeneration):
        await AnswerService(retriever(), RawProvider(), GenerationConfig()).answer("q", SCOPE)


@pytest.mark.parametrize("text", ["Unsupported label [E99]", "bad\x00text", "bad\ud800text"])
async def test_generated_prose_cannot_hide_invalid_labels_or_unicode(text):
    value = supported()
    value["claims"][0]["text"] = text
    with pytest.raises(InvalidGeneration):
        await AnswerService(retriever(), FakeGenerator(value), GenerationConfig()).answer(
            "q", SCOPE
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
