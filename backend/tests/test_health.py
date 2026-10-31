import pytest
from httpx import ASGITransport, AsyncClient

from app import __version__
from app.core.config import Settings
from app.main import create_app

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client():
    settings = Settings(_env_file=None, environment="test", cors_origins=["http://localhost:5173"])
    async with AsyncClient(
        transport=ASGITransport(app=create_app(settings)), base_url="http://test"
    ) as test_client:
        yield test_client


async def test_liveness_contract_without_external_services(client):
    response = await client.get("/api/v1/health/live")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "versionlens-api",
        "version": __version__,
    }


async def test_app_creation_and_liveness_never_construct_model_or_database(monkeypatch):
    from unittest.mock import Mock

    builder = Mock(side_effect=AssertionError("Unexpected answer dependency initialization"))
    monkeypatch.setattr("app.api.dependencies.AnswerRuntime._build", builder)
    application = create_app(Settings(_env_file=None))
    async with application.router.lifespan_context(application):
        async with AsyncClient(
            transport=ASGITransport(app=application), base_url="http://test"
        ) as test_client:
            assert (await test_client.get("/api/v1/health/live")).status_code == 200
    builder.assert_not_called()


async def test_openapi_exposes_liveness_contract(client):
    schema = (await client.get("/openapi.json")).json()
    operation = schema["paths"]["/api/v1/health/live"]["get"]
    assert operation["responses"]["200"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/LivenessResponse"
    }


async def test_unknown_routes_are_not_successful(client):
    assert (await client.get("/api/v1/ask")).status_code == 404


@pytest.mark.parametrize(
    ("origin", "allowed"),
    [("http://localhost:5173", True), ("https://untrusted.example", False)],
)
async def test_cors_preflight_allows_only_configured_origins(client, origin, allowed):
    response = await client.options(
        "/api/v1/health/live",
        headers={"Origin": origin, "Access-Control-Request-Method": "GET"},
    )
    assert response.status_code == (200 if allowed else 400)
    assert response.headers.get("access-control-allow-origin") == (origin if allowed else None)
