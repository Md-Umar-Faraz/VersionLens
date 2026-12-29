import json
import logging
from unittest.mock import AsyncMock

import pytest
from generation_support import CHUNK, SCOPE, FakeGenerator, retriever
from httpx import ASGITransport, AsyncClient

from app.api.dependencies import AnswerRuntime
from app.core.config import Settings
from app.main import create_app
from app.retrieval.models import RetrievalError
from app.services.answers import AnswerService
from app.services.generation.errors import (
    GenerationTimeout,
    GenerationUnavailable,
    InvalidGeneration,
    PromptTooLarge,
)
from app.services.generation.models import GenerationConfig

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def application():
    settings = Settings(_env_file=None)
    app = create_app(settings)
    app.state.answer_runtime = AnswerRuntime(
        settings, lambda: AnswerService(retriever(), FakeGenerator(), GenerationConfig())
    )
    return app


async def test_answer_route_and_openapi(application):
    async with AsyncClient(
        transport=ASGITransport(app=application), base_url="http://test"
    ) as client:
        response = await client.post(
            "/api/v1/answers", json={"question": "q", "scope": SCOPE.model_dump()}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["scope"] == SCOPE.model_dump()
        assert data["citations"][0]["chunk"]["chunk_id"].startswith("chunk_")
        assert data["claims"] == [
            {
                "text": CHUNK.content,
                "supports": [
                    {"evidence_id": data["citations"][0]["evidence_id"], "quote": CHUNK.content}
                ],
            }
        ]
        assert data["prompt_revision"] == "quote-first-v3"
        schema = (await client.get("/openapi.json")).json()
        assert "post" in schema["paths"]["/api/v1/answers"]


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "q"},
        {"question": " ", "scope": SCOPE.model_dump()},
        {"question": "q", "scope": SCOPE.model_dump() | {"version": "latest"}},
        {"question": "q", "scope": SCOPE.model_dump(), "model": "other:1"},
        {"question": "q", "scope": {"library_name": "example", "version": "1.0"}},
    ],
)
async def test_request_requires_explicit_scope_and_no_model_override(application, payload):
    async with AsyncClient(
        transport=ASGITransport(app=application), base_url="http://test"
    ) as client:
        assert (await client.post("/api/v1/answers", json=payload)).status_code == 422
    assert application.state.answer_runtime.service is None


@pytest.mark.parametrize(
    "error,status,code",
    [
        (GenerationTimeout("timeout"), 504, "generation_timeout"),
        (GenerationUnavailable("missing"), 503, "generation_unavailable"),
        (InvalidGeneration("secret"), 502, "generation_failed"),
        (RetrievalError("secret"), 503, "retrieval_failed"),
        (PromptTooLarge("secret"), 422, "invalid_answer_request"),
    ],
)
async def test_error_mapping_never_returns_success(application, error, status, code):
    application.state.answer_runtime.answer = AsyncMock(side_effect=error)
    async with AsyncClient(
        transport=ASGITransport(app=application), base_url="http://test"
    ) as client:
        response = await client.post(
            "/api/v1/answers", json={"question": "q", "scope": SCOPE.model_dump()}
        )
    assert response.status_code == status and response.json()["detail"]["code"] == code
    assert "secret" not in response.text


async def test_missing_db_is_explicit_without_startup_io():
    app = create_app(Settings(_env_file=None))
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.get("/api/v1/health/live")).status_code == 200
            assert (
                app.state.answer_runtime.service is None and app.state.answer_runtime.engine is None
            )
            response = await client.post(
                "/api/v1/answers", json={"question": "q", "scope": SCOPE.model_dump()}
            )
            assert response.status_code == 503


async def test_post_cors_uses_existing_origin_restriction(application):
    async with AsyncClient(
        transport=ASGITransport(app=application), base_url="http://test"
    ) as client:
        for origin, expected in [("http://localhost:5173", 200), ("https://evil.example", 400)]:
            response = await client.options(
                "/api/v1/answers",
                headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
            )
            assert response.status_code == expected


@pytest.mark.parametrize(
    "kind,status,code",
    [
        ("long", 422, "query_too_long"),
        ("embedding", 503, "embedding_unavailable"),
        ("corpus", 404, "corpus_not_found"),
    ],
)
async def test_known_retrieval_causes_are_actionable_and_redacted(application, kind, status, code):
    from app.database.contracts import CorpusNotFound
    from app.services.embeddings.errors import InputTooLong, ModelUnavailable

    error = RetrievalError("branch failed")
    error.__cause__ = {
        "long": InputTooLong,
        "embedding": ModelUnavailable,
        "corpus": CorpusNotFound,
    }[kind]("private diagnostic")
    application.state.answer_runtime.answer = AsyncMock(side_effect=error)
    async with AsyncClient(
        transport=ASGITransport(app=application), base_url="http://test"
    ) as client:
        response = await client.post(
            "/api/v1/answers", json={"question": "q", "scope": SCOPE.model_dump()}
        )
    assert response.status_code == status and response.json()["detail"]["code"] == code
    assert "private diagnostic" not in response.text


@pytest.mark.parametrize(
    "kind",
    [
        "schema",
        "structural",
        "citation",
        "whitespace",
        "unknown_id",
        "legacy_text",
        "provider",
        "envelope",
        "json",
    ],
)
async def test_generation_diagnostics_are_safe_and_preserve_http(application, caplog, kind):
    from generation_support import supported

    from app.services.generation.models import GenerationResult

    secret = "PRIVATE_INPUT_PASSWORD_DOCUMENT"
    value = supported()
    generator = FakeGenerator()
    expected = "schema_validation"
    if kind == "schema":
        value.update(status="insufficient_evidence", unanswered=[secret])
        generator = FakeGenerator(value)
    elif kind == "structural":
        value[secret] = secret
        generator = FakeGenerator(value)
    elif kind == "citation":
        value["claims"][0]["quote"] = secret
        generator = FakeGenerator(value)
        expected = "answer_validation"
    elif kind == "whitespace":
        claim = value["claims"][0]
        claim["quote"] = claim["quote"].replace(" ", "\t", 1)
        generator = FakeGenerator(value)
        expected = "answer_validation"
    elif kind == "unknown_id":
        value["claims"][0]["evidence_ids"] = ["E9"]
        generator = FakeGenerator(value)
        expected = "answer_validation"
    elif kind == "legacy_text":
        value["claims"][0]["text"] = secret
        generator = FakeGenerator(value)
    elif kind == "provider":
        generator = FakeGenerator(error=RuntimeError(secret))
        expected = "provider_execution"
    elif kind == "envelope":
        generator = FakeGenerator(
            error=InvalidGeneration("Ollama returned an incomplete or unexpected completion")
        )
        expected = "response_envelope"
    else:
        generator.generate = AsyncMock(
            return_value=GenerationResult(secret, "qwen3:4b", "a" * 64, 100, 50)
        )
        expected = "json_parsing"
    application.state.answer_runtime.service = AnswerService(
        retriever(), generator, GenerationConfig()
    )
    with caplog.at_level(logging.ERROR):
        async with AsyncClient(
            transport=ASGITransport(app=application), base_url="http://test"
        ) as client:
            response = await client.post(
                "/api/v1/answers", json={"question": secret, "scope": SCOPE.model_dump()}
            )
    assert response.status_code == 502
    assert response.json() == {
        "detail": {
            "code": "generation_failed",
            "message": "Answer generation failed validation or execution",
        }
    }
    records = [r for r in caplog.records if r.name.endswith("generation.diagnostics")]
    assert len(records) == 1
    diagnostic = json.loads(records[0].getMessage().split("diagnostic=", 1)[1])
    assert diagnostic["failure_stage"] == expected
    assert "claim_quote_mismatch" not in diagnostic
    if kind == "citation":
        assert diagnostic["quote_mismatch"]["category"] == "unclassified_source_mismatch"
        assert diagnostic["quote_mismatch"]["classification_failed"] is False
    elif kind == "whitespace":
        assert diagnostic["quote_mismatch"]["whitespace_subtype"] == "space_to_tab"
        assert "asyncio.create_task" not in caplog.text
    else:
        assert "quote_mismatch" not in diagnostic
    assert records[0].exc_info is None
    assert secret not in caplog.text
    if kind in {"citation", "unknown_id"}:
        expected_message = (
            "Unknown evidence ID"
            if kind == "unknown_id"
            else "Quote is not an exact substring of referenced evidence content"
        )
        assert diagnostic["chain"][-1] == {
            "exception_type": "ValueError",
            "safe_message": expected_message,
            "validation": [],
        }
        assert "E9" not in caplog.text
        assert value["claims"][0]["quote"] not in caplog.text
    if kind in {"structural", "legacy_text"}:
        assert "extra_forbidden" in caplog.text
    if kind == "schema":
        assert "Answered results need claims; abstentions must have none" in caplog.text
        assert diagnostic["chain"][-1]["exception_type"] == "ValidationError"


async def test_diagnostic_handler_failure_preserves_original_exception(application, monkeypatch):
    from fastapi import HTTPException

    from app.api.answers import AnswerRequest, answer
    from app.services.generation import diagnostics

    error = InvalidGeneration("private content")
    application.state.answer_runtime.answer = AsyncMock(side_effect=error)

    def broken_handler(*args, **kwargs):
        raise ValueError("closed log stream")

    monkeypatch.setattr(diagnostics.logger, "error", broken_handler)
    with pytest.raises(HTTPException) as caught:
        await answer(AnswerRequest(question="q", scope=SCOPE), application.state.answer_runtime)
    assert caught.value.status_code == 502
    assert caught.value.__cause__ is error


async def test_diagnostics_ignore_suppressed_context_and_arbitrary_values(caplog):
    from app.services.generation.diagnostics import log_generation_failure

    error = InvalidGeneration("private prompt")
    error.__context__ = json.JSONDecodeError("private message", "private document", 0)
    error.__suppress_context__ = True
    with caplog.at_level(logging.ERROR):
        log_generation_failure(error)
    assert "private" not in caplog.text
    assert '"failure_stage": "unclassified"' in caplog.text


async def test_question_max_length_4000_and_production_single_attempt(monkeypatch):
    from app.api.dependencies import AnswerRuntime
    from app.core.config import Settings
    from app.services.answers import AnswerService
    from app.services.generation.models import GenerationResult

    calls = 0

    class CountingInvalidGenerator(FakeGenerator):
        async def generate(self, request):
            nonlocal calls
            calls += 1
            return GenerationResult(
                json.dumps(
                    {
                        "status": "answered",
                        "claims": [{"quote": "not in source", "evidence_ids": ["E1"]}],
                        "unanswered": [],
                    }
                ),
                "nvidia/nemotron-3-nano-30b-a3b:free",
                "a" * 64,
                50,
                20,
            )

    monkeypatch.setenv("VERSIONLENS_ENVIRONMENT", "production")
    monkeypatch.setenv("VERSIONLENS_GENERATION__PROVIDER", "openrouter")
    monkeypatch.setenv("VERSIONLENS_GENERATION__MODEL", "openrouter/free")
    settings = Settings(_env_file=None)
    assert settings.generation.validation_retries == 0
    assert settings.generation.timeout_seconds == 50

    wide_budget_gen = settings.generation.model_copy(update={"context_tokens": 8192})
    app = create_app(settings)
    app.state.answer_runtime = AnswerRuntime(
        settings,
        lambda: AnswerService(retriever(), CountingInvalidGenerator(), wide_budget_gen),
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # 4000 chars accepted and performs strictly 1 provider call even when validation fails.
        resp_4000 = await client.post(
            "/api/v1/answers",
            json={"question": "q" * 4000, "scope": SCOPE.model_dump()},
        )
        assert resp_4000.status_code == 502
        assert calls == 1

        # 4001 chars rejected before generation.
        resp_4001 = await client.post(
            "/api/v1/answers",
            json={"question": "q" * 4001, "scope": SCOPE.model_dump()},
        )
        assert resp_4001.status_code == 422
        assert calls == 1
