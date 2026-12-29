from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import OperationalError

from app import __version__
from app.core.config import Settings
from app.database.health import DatabaseReadiness, check_database_readiness
from app.main import create_app
from app.services.generation.models import GenerationConfig, compact_json
from app.services.generation.ollama import check_ollama_readiness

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
    builder = Mock(side_effect=AssertionError("Unexpected answer dependency initialization"))
    monkeypatch.setattr("app.api.dependencies.AnswerRuntime._build", builder)
    application = create_app(Settings(_env_file=None))
    async with application.router.lifespan_context(application):
        async with AsyncClient(
            transport=ASGITransport(app=application), base_url="http://test"
        ) as test_client:
            assert (await test_client.get("/api/v1/health/live")).status_code == 200
    builder.assert_not_called()


async def test_openapi_exposes_liveness_and_readiness_contracts(client):
    schema = (await client.get("/openapi.json")).json()
    live_op = schema["paths"]["/api/v1/health/live"]["get"]
    assert live_op["responses"]["200"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/LivenessResponse"
    }
    ready_op = schema["paths"]["/api/v1/health/ready"]["get"]
    assert ready_op["responses"]["200"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/ReadinessResponse"
    }
    assert ready_op["responses"]["503"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/ReadinessResponse"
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


async def test_readiness_returns_503_when_database_unconfigured(monkeypatch):
    async def ollama_down(_config):
        return "unavailable", False

    monkeypatch.setattr("app.api.health.check_ollama_readiness", ollama_down)
    app = create_app(Settings(_env_file=None))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as test_client:
        live = await test_client.get("/api/v1/health/live")
        assert live.status_code == 200
        ready = await test_client.get("/api/v1/health/ready")
    assert ready.status_code == 503
    payload = ready.json()
    assert payload["status"] == "unavailable"
    assert payload["service"] == "versionlens-api"
    assert payload["version"] == __version__
    assert payload["dependencies"]["database"] == {"status": "unconfigured"}
    assert payload["dependencies"]["pgvector"] == {"status": "unknown", "version": None}
    assert payload["dependencies"]["migrations"]["status"] == "unknown"
    assert payload["dependencies"]["migrations"]["expected_revision"] == "0002"
    assert payload["dependencies"]["ollama"] == {
        "status": "unavailable",
        "model_configured": "qwen3:4b",
        "model_available": False,
    }


@pytest.mark.parametrize(
    ("ollama_result", "expected_status", "expected_ollama"),
    [
        (("ready", True), "ready", "ready"),
        (("model_missing", False), "degraded", "model_missing"),
        (("unavailable", False), "degraded", "unavailable"),
    ],
)
async def test_readiness_returns_200_when_mandatory_dependencies_ready(
    monkeypatch, ollama_result, expected_status, expected_ollama
):
    db_ready = DatabaseReadiness(
        database_status="ready",
        pgvector_status="ready",
        pgvector_version="0.8.7",
        migrations_status="ready",
        current_revision="0002",
        expected_revision="0002",
    )
    monkeypatch.setattr("app.api.health.check_database_readiness", lambda _settings: db_ready)

    async def fake_ollama(_config):
        return ollama_result

    monkeypatch.setattr("app.api.health.check_ollama_readiness", fake_ollama)
    app = create_app(
        Settings(
            _env_file=None,
            database_url="postgresql+psycopg://versionlens:secret-pw@127.0.0.1:5432/versionlens",
        )
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as test_client:
        response = await test_client.get("/api/v1/health/ready")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == expected_status
    assert data["dependencies"]["database"] == {"status": "ready"}
    assert data["dependencies"]["pgvector"] == {"status": "ready", "version": "0.8.7"}
    assert data["dependencies"]["migrations"] == {
        "status": "ready",
        "current_revision": "0002",
        "expected_revision": "0002",
    }
    assert data["dependencies"]["ollama"] == {
        "status": expected_ollama,
        "model_configured": "qwen3:4b",
        "model_available": ollama_result[1],
    }
    assert "secret-pw" not in response.text
    assert "127.0.0.1" not in response.text


@pytest.mark.parametrize(
    "db_result",
    [
        DatabaseReadiness("unavailable", "unknown", None, "unknown", None, "0002"),
        DatabaseReadiness("ready", "unavailable", None, "ready", "0002", "0002"),
        DatabaseReadiness("ready", "ready", "0.8.7", "outdated", "0001", "0002"),
    ],
)
async def test_readiness_returns_503_when_mandatory_dependency_fails(monkeypatch, db_result):
    monkeypatch.setattr("app.api.health.check_database_readiness", lambda _settings: db_result)

    async def ollama_ready(_config):
        return "ready", True

    monkeypatch.setattr("app.api.health.check_ollama_readiness", ollama_ready)
    app = create_app(Settings(_env_file=None))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as test_client:
        ready = await test_client.get("/api/v1/health/ready")
        live = await test_client.get("/api/v1/health/live")
    assert ready.status_code == 503
    assert ready.json()["status"] == "unavailable"
    assert live.status_code == 200


def test_check_database_readiness_redacts_errors_and_disposes_engine(monkeypatch):
    engine = Mock()
    engine.connect.side_effect = OperationalError(
        "SELECT 1", {"password": "private-db-password"}, Exception("connection refused")
    )
    monkeypatch.setattr("app.database.health.create_database_engine", lambda _settings: engine)
    settings = Settings(
        _env_file=None,
        database_url="postgresql+psycopg://versionlens:private-db-password@127.0.0.1:5432/versionlens",
    )
    result = check_database_readiness(settings)
    assert result.database_status == "unavailable"
    assert result.pgvector_status == "unknown"
    assert result.migrations_status == "unknown"
    assert result.expected_revision == "0002"
    engine.dispose.assert_called_once()


def test_check_database_readiness_reads_select1_pgvector_and_alembic(monkeypatch):
    class FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def scalar(self, statement, params=None):
            sql = str(statement)
            if sql == "SELECT 1":
                return 1
            if "pg_extension" in sql:
                return "0.8.7"
            raise AssertionError(f"Unexpected SQL: {sql}")

    engine = Mock()
    engine.connect.return_value = FakeConnection()
    monkeypatch.setattr("app.database.health.create_database_engine", lambda _settings: engine)
    monkeypatch.setattr(
        "app.database.health.MigrationContext.configure",
        lambda _conn: SimpleNamespace(get_current_revision=lambda: "0002"),
    )
    settings = Settings(
        _env_file=None,
        database_url="postgresql+psycopg://versionlens:pw@127.0.0.1:5432/versionlens",
    )
    result = check_database_readiness(settings)
    assert result == DatabaseReadiness("ready", "ready", "0.8.7", "ready", "0002", "0002")
    engine.dispose.assert_called_once()


async def test_check_ollama_readiness_handles_statuses(monkeypatch):
    class FakeResponse:
        def __init__(self, body, status=200, content_type="application/json", headers=None):
            self.body = body if isinstance(body, bytes) else compact_json(body).encode()
            self.status = status
            self.content_type = content_type
            self.headers = headers or {}
            self.content = self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def iter_chunked(self, _size):
            yield self.body

    class FakeSession:
        def __init__(self, response):
            self.response = response

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def request(self, _method, _url, **_kwargs):
            if isinstance(self.response, Exception):
                raise self.response
            return self.response

    def install(response):
        monkeypatch.setattr(
            "app.services.generation.ollama.aiohttp.ClientSession",
            lambda **_kw: FakeSession(response),
        )

    config = GenerationConfig()
    install(FakeResponse({"models": [{"name": "qwen3:4b", "digest": "a" * 64}]}))
    assert await check_ollama_readiness(config) == ("ready", True)

    install(FakeResponse({"models": [{"name": "other:1", "digest": "a" * 64}]}))
    assert await check_ollama_readiness(config) == ("model_missing", False)

    install(FakeResponse({"models": [{"name": "qwen3:4b", "digest": "bad"}]}))
    assert await check_ollama_readiness(config) == ("model_missing", False)

    install(FakeResponse({}, status=503))
    assert await check_ollama_readiness(config) == ("unavailable", False)

    install(aiohttp.ClientConnectionError())
    assert await check_ollama_readiness(config) == ("unavailable", False)

    install(TimeoutError())
    assert await check_ollama_readiness(config) == ("unavailable", False)


async def test_readiness_caches_alembic_head_and_coalesces_within_5s_ttl(monkeypatch):
    import asyncio

    from app.api.health import ReadinessCache
    from app.database.health import _expected_alembic_head

    _expected_alembic_head.cache_clear()
    assert _expected_alembic_head() == "0002"
    assert _expected_alembic_head() == "0002"
    assert _expected_alembic_head.cache_info().hits >= 1

    calls = 0
    db_state = [
        DatabaseReadiness("ready", "ready", "0.8.7", "ready", "0002", "0002"),
        DatabaseReadiness("unavailable", "unknown", None, "unknown", None, "0002"),
        DatabaseReadiness("ready", "ready", "0.8.7", "ready", "0002", "0002"),
    ]

    def fake_db_check(_settings):
        nonlocal calls
        calls += 1
        return db_state[min(calls - 1, len(db_state) - 1)]

    monkeypatch.setattr("app.api.health.check_database_readiness", fake_db_check)
    monkeypatch.setattr(
        "app.api.health.check_ollama_readiness", AsyncMock(return_value=("ready", True))
    )

    clock = [100.0]
    app = create_app(Settings(_env_file=None))
    app.state.readiness_cache = ReadinessCache(ttl_seconds=5.0, clock=lambda: clock[0])

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as test_client:
        # Concurrent calls within TTL execute only one probe.
        r1, r2 = await asyncio.gather(
            test_client.get("/api/v1/health/ready"),
            test_client.get("/api/v1/health/ready"),
        )
        assert r1.status_code == 200 and r2.status_code == 200
        assert calls == 1

        # Within 5s TTL -> cache hit, no extra DB query.
        clock[0] += 4.9
        r3 = await test_client.get("/api/v1/health/ready")
        assert r3.status_code == 200
        assert calls == 1

        # After 5s TTL -> refreshes and returns unhealthy 503 accurately.
        clock[0] += 0.2
        r4 = await test_client.get("/api/v1/health/ready")
        assert r4.status_code == 503
        assert calls == 2

        # Unhealthy 503 is NOT cached past the 5s TTL.
        clock[0] += 5.1
        r5 = await test_client.get("/api/v1/health/ready")
        assert r5.status_code == 200
        assert calls == 3
