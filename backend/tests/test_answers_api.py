from unittest.mock import AsyncMock

import pytest
from generation_support import SCOPE, FakeGenerator, retriever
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
