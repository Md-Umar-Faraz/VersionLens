"""Unit tests for Milestone 17 database hardening: pool config, admin split, lifespan engine."""

import asyncio
from unittest.mock import Mock

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.api.dependencies import AnswerRuntime
from app.core.config import Settings
from app.database.connection import create_admin_database_engine, create_database_engine
from app.database.health import DatabaseReadiness, check_database_readiness
from app.main import create_app


def test_pool_settings_defaults_and_bounds():
    default = Settings(_env_file=None)
    assert default.database_pool_size == 5
    assert default.database_max_overflow == 5

    custom = Settings(_env_file=None, database_pool_size=12, database_max_overflow=8)
    assert custom.database_pool_size == 12
    assert custom.database_max_overflow == 8

    with pytest.raises(ValidationError):
        Settings(_env_file=None, database_pool_size=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, database_pool_size=21)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, database_max_overflow=-1)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, database_max_overflow=21)


def test_admin_engine_requires_explicit_admin_url():
    settings = Settings(
        _env_file=None,
        database_url="postgresql+psycopg://versionlens_app:pw@127.0.0.1:5432/versionlens",
        admin_database_url=None,
    )
    with pytest.raises(ValueError, match="VERSIONLENS_ADMIN_DATABASE_URL"):
        create_admin_database_engine(settings)


def test_create_database_engine_applies_configured_pool_bounds(monkeypatch):
    captured: dict[str, object] = {}

    def fake_create_engine(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return Mock()

    monkeypatch.setattr("app.database.connection.create_engine", fake_create_engine)
    settings = Settings(
        _env_file=None,
        database_url="postgresql+psycopg://versionlens_app:secret@127.0.0.1:5432/versionlens",
        database_pool_size=7,
        database_max_overflow=3,
    )
    create_database_engine(settings)
    assert captured["pool_size"] == 7
    assert captured["max_overflow"] == 3
    assert captured["pool_pre_ping"] is True
    assert captured["hide_parameters"] is True


def test_check_database_readiness_does_not_dispose_borrowed_engine():
    engine = Mock()
    conn = Mock()
    conn.scalar.side_effect = [1, "0.8.7"]
    engine.connect.return_value.__enter__ = Mock(return_value=conn)
    engine.connect.return_value.__exit__ = Mock(return_value=False)

    settings = Settings(_env_file=None)
    # Patch MigrationContext so no real dialect inspection runs on Mock
    from unittest.mock import patch

    with patch("app.database.health.MigrationContext.configure") as mock_mc:
        mock_mc.return_value.get_current_revision.return_value = "0002"
        result = check_database_readiness(settings, engine=engine)

    assert result.database_status == "ready"
    assert result.pgvector_status == "ready"
    assert result.pgvector_version == "0.8.7"
    assert result.migrations_status == "ready"
    engine.dispose.assert_not_called()


@pytest.mark.anyio
async def test_lifespan_reuses_shared_engine_and_disposes_once_on_shutdown(monkeypatch):
    engine = Mock()
    engine.dialect.name = "postgresql"
    create_calls = 0

    def fake_create(_settings):
        nonlocal create_calls
        create_calls += 1
        return engine

    db_ready = DatabaseReadiness("ready", "ready", "0.8.7", "ready", "0002", "0002")
    monkeypatch.setattr("app.main.create_database_engine", fake_create)
    monkeypatch.setattr(
        "app.api.health.check_database_readiness",
        lambda _settings, eng: assert_same_engine(eng, engine) or db_ready,
    )

    def assert_same_engine(actual, expected):
        assert actual is expected
        return None

    async def fake_ollama(_cfg):
        return "ready", True

    monkeypatch.setattr("app.api.health.check_ollama_readiness", fake_ollama)

    conn = Mock()
    result_proxy = Mock()
    result_proxy.mappings.return_value = []
    conn.execute.return_value = result_proxy
    engine.connect.return_value.__enter__ = Mock(return_value=conn)
    engine.connect.return_value.__exit__ = Mock(return_value=False)

    settings = Settings(
        _env_file=None,
        database_url="postgresql+psycopg://versionlens_app:secret@127.0.0.1:5432/versionlens",
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        assert app.state.db_engine is engine
        assert app.state.answer_runtime.engine is engine
        assert create_calls == 1
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.get("/api/v1/corpora")).status_code == 200
            assert (await client.get("/api/v1/corpora/revisions")).status_code == 200
            assert (await client.get("/api/v1/health/ready")).status_code == 200
            assert (await client.get("/api/v1/corpora")).status_code == 200
        engine.dispose.assert_not_called()

    assert create_calls == 1
    engine.dispose.assert_called_once_with()
    assert app.state.db_engine is None


@pytest.mark.anyio
async def test_lifespan_waits_for_inflight_answer_before_disposing_engine(monkeypatch):
    events: list[str] = []
    engine = Mock()
    engine.dispose.side_effect = lambda: events.append("dispose")
    monkeypatch.setattr("app.main.create_database_engine", lambda _s: engine)

    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_answer():
        started.set()
        await release.wait()
        events.append("answer_done")
        return Mock()

    settings = Settings(
        _env_file=None,
        database_url="postgresql+psycopg://versionlens_app:secret@127.0.0.1:5432/versionlens",
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        task = asyncio.create_task(slow_answer())
        app.state.answer_runtime.active = task
        await started.wait()

        async def release_soon():
            await asyncio.sleep(0.05)
            release.set()

        asyncio.create_task(release_soon())

    assert events == ["answer_done", "dispose"]


@pytest.mark.anyio
async def test_lifespan_unconfigured_db_makes_no_engine_calls(monkeypatch):
    def fail_create(_settings):
        raise AssertionError("Must not create DB engine when database_url is None")

    monkeypatch.setattr("app.main.create_database_engine", fail_create)
    app = create_app(Settings(_env_file=None, database_url=None))
    async with app.router.lifespan_context(app):
        assert app.state.db_engine is None
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            live = await client.get("/api/v1/health/live")
            corpora = await client.get("/api/v1/corpora")
    assert live.status_code == 200
    assert corpora.status_code == 503


@pytest.mark.anyio
async def test_answer_runtime_does_not_dispose_borrowed_engine():
    engine = Mock()
    runtime = AnswerRuntime(Settings(_env_file=None), engine=engine)
    await runtime.close()
    engine.dispose.assert_not_called()


def test_reindex_and_isolated_eval_require_admin_url(monkeypatch):
    import importlib.util
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    runtime_only = Settings(
        _env_file=None,
        database_url="postgresql+psycopg://versionlens_app:pw@127.0.0.1:5432/versionlens",
        admin_database_url=None,
    )

    reindex_spec = importlib.util.spec_from_file_location(
        "reindex_corpora_test", repo_root / "scripts" / "reindex_corpora.py"
    )
    assert reindex_spec is not None and reindex_spec.loader is not None
    reindex_mod = importlib.util.module_from_spec(reindex_spec)
    reindex_spec.loader.exec_module(reindex_mod)
    monkeypatch.setattr(reindex_mod, "Settings", lambda: runtime_only)
    with pytest.raises(ValueError, match="VERSIONLENS_ADMIN_DATABASE_URL"):
        asyncio.run(reindex_mod.main())

    eval_spec = importlib.util.spec_from_file_location(
        "evaluate_rag_test", repo_root / "scripts" / "evaluate_rag.py"
    )
    assert eval_spec is not None and eval_spec.loader is not None
    eval_mod = importlib.util.module_from_spec(eval_spec)
    eval_spec.loader.exec_module(eval_mod)
    monkeypatch.setattr(eval_mod, "Settings", lambda: runtime_only)
    with pytest.raises(ValueError, match="VERSIONLENS_ADMIN_DATABASE_URL"):
        asyncio.run(
            eval_mod.run_evaluation(
                output_path=repo_root / ".cache" / "unused-eval-test.json",
                isolated_clean_parse=True,
            )
        )
