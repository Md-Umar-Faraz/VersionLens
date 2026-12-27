import io
from pathlib import Path
from unittest.mock import Mock

import pytest
from alembic import command
from alembic.config import Config
from embedding_support import PROFILE, make_chunks
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import OperationalError

from app.core.config import Settings
from app.database.connection import create_database_engine
from app.database.contracts import StorageError, prepare_plan
from app.database.postgres import (
    PostgresVectorRepository,
    _extract_keyword_plan,
    anchored_keyword_statement,
    keyword_statement,
    search_statement,
)
from app.database.schema import cache, members


def test_database_url_is_optional_validated_and_redacted():
    assert Settings(_env_file=None).database_url is None
    with pytest.raises(ValueError, match="required"):
        create_database_engine(Settings(_env_file=None))
    url = "postgresql+psycopg://user:private-password@127.0.0.1/versionlens"
    settings = Settings(_env_file=None, database_url=url)
    assert "private-password" not in repr(settings)
    assert "private-password" not in settings.model_dump_json()
    engine = create_database_engine(settings)
    assert engine.hide_parameters and not engine.echo
    engine.dispose()
    with pytest.raises(ValidationError) as caught:
        Settings(_env_file=None, database_url="sqlite:///private-password")
    assert "private-password" not in str(caught.value)


@pytest.mark.parametrize(
    "name,value",
    [
        ("database_connect_timeout", 0),
        ("database_statement_timeout_ms", 0),
        ("embedding_batch_size", 65),
    ],
)
def test_settings_reject_unbounded_operations(name, value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{name: value})


def test_search_sql_filters_materialized_scope_before_cosine_and_top_k():
    scope = prepare_plan(make_chunks(), PROFILE, "r1").scope
    statement = search_statement(scope, (1.0, 0.0, 0.0), 5)
    compiled = statement.compile(dialect=postgresql.dialect())
    sql = str(compiled)
    assert "AS MATERIALIZED" in sql
    assert sql.index("WHERE corpora.corpus_id") < sql.index("<=>")
    for column in ("library_name", "version", "profile_id", "state"):
        assert f"corpora.{column} =" in sql
    assert "ORDER BY" in sql and "scoped_chunks.chunk_id" in sql and "LIMIT" in sql
    assert scope.corpus_id not in sql and scope.corpus_id in compiled.params.values()


def test_database_constraints_enforce_membership_and_dimensions():
    targets = {
        tuple(e.target_fullname for e in fk.elements) for fk in members.foreign_key_constraints
    }
    assert (
        "corpora.corpus_id",
        "corpora.library_name",
        "corpora.version",
        "corpora.profile_id",
    ) in targets
    assert ("embedding_cache.profile_id", "embedding_cache.content_hash") in targets
    assert (
        "chunks.chunk_id",
        "chunks.document_id",
        "chunks.library_name",
        "chunks.version",
        "chunks.content_hash",
    ) in targets
    checks = [str(c.sqltext) for c in cache.constraints if hasattr(c, "sqltext")]
    assert "vector_dims(embedding) = dimension" in checks


def test_offline_migration_generates_schema_without_database():
    output = io.StringIO()
    config = Config(str(Path(__file__).parents[1] / "alembic.ini"), output_buffer=output)
    command.upgrade(config, "head", sql=True)
    sql = output.getvalue()
    for table in (
        "embedding_profiles",
        "documents",
        "chunks",
        "embedding_cache",
        "corpora",
        "corpus_chunks",
    ):
        assert f"CREATE TABLE {table}" in sql
    assert "vector_dims(embedding)" in sql and "VECTOR" in sql
    assert "CREATE EXTENSION" not in sql


def test_database_failure_is_wrapped_without_exposing_parameters():
    engine = Mock()
    engine.dialect.name = "postgresql"
    engine.connect.side_effect = OperationalError(
        "secret query", {"password": "private"}, Exception()
    )
    repo = PostgresVectorRepository(engine)
    with pytest.raises(StorageError) as caught:
        repo.contains(prepare_plan(make_chunks(), PROFILE, "r1"))
    assert "private" not in str(caught.value) and "secret" not in str(caught.value)


def test_keyword_sql_is_parameterized_and_scope_precedes_limit():
    scope = prepare_plan(make_chunks(), PROFILE, "r1").scope
    query = "'); DROP TABLE chunks; --"
    compiled = keyword_statement(scope, query, 5).compile(dialect=postgresql.dialect())
    sql = str(compiled)
    assert query not in sql and query in compiled.params.values()
    assert "plainto_tsquery('pg_catalog.simple'::regconfig" in sql
    assert "ts_rank_cd" in sql and "@@" in sql
    for name in ("corpus_id", "library_name", "version", "profile_id", "state"):
        assert f"corpora.{name} =" in sql
    assert sql.index("WHERE") < sql.index("ORDER BY") < sql.index("LIMIT")
    assert "chunks.chunk_id" in sql.split("ORDER BY")[1]


def test_anchored_keyword_sql_is_parameterized_and_scoped():
    scope = prepare_plan(make_chunks(), PROFILE, "r1").scope
    focused, pair = _extract_keyword_plan(
        "How does asyncio.as_completed work with asynchronous iteration?"
    )
    assert focused == "asyncio as_completed work asynchronous iteration"
    assert pair is not None
    anchor_expr, rank_expr = pair
    assert "(as & completed)" in anchor_expr
    compiled = anchored_keyword_statement(scope, anchor_expr, rank_expr, 5).compile(
        dialect=postgresql.dialect()
    )
    sql = str(compiled)
    assert anchor_expr not in sql and anchor_expr in compiled.params.values()
    assert rank_expr not in sql and rank_expr in compiled.params.values()
    assert "to_tsquery('pg_catalog.simple'::regconfig" in sql
    for name in ("corpus_id", "library_name", "version", "profile_id", "state"):
        assert f"corpora.{name} =" in sql
    assert sql.index("WHERE") < sql.index("ORDER BY") < sql.index("LIMIT")


def test_extract_keyword_plan_preserves_plain_strict_and_queries():
    focused, pair = _extract_keyword_plan("max absentterm")
    assert focused is None
    assert pair is None


def test_pgbouncer_engine_omits_startup_options_and_disables_prepared_statements(monkeypatch):
    captured: dict[str, object] = {}
    mock_engine = Mock()

    def fake_create_engine(url, **kwargs):
        captured.update(kwargs)
        return mock_engine

    monkeypatch.setattr("app.database.connection.create_engine", fake_create_engine)
    monkeypatch.setattr("app.database.connection.event.listens_for", lambda *_a: lambda fn: fn)

    # Direct mode keeps startup options.
    direct = Settings(
        _env_file=None,
        database_url="postgresql+psycopg://versionlens_app:pw@127.0.0.1:5432/versionlens",
        database_pgbouncer=False,
        database_statement_timeout_ms=12345,
    )
    create_database_engine(direct)
    assert "options" in captured["connect_args"]
    assert "12345" in captured["connect_args"]["options"]
    assert "prepare_threshold" not in captured["connect_args"]

    # PgBouncer mode omits startup options and disables psycopg3 prepared statements.
    captured.clear()
    listeners: list[tuple[object, str]] = []
    monkeypatch.setattr(
        "app.database.connection.event.listens_for",
        lambda target, name: lambda fn: listeners.append((target, name)) or fn,
    )
    pooled = Settings(
        _env_file=None,
        database_url="postgresql+psycopg://versionlens_app:pw@ep-example-pooler.neon.tech:5432/versionlens?sslmode=require",
        database_pgbouncer=True,
        database_statement_timeout_ms=12345,
    )
    create_database_engine(pooled)
    assert "options" not in captured["connect_args"]
    assert captured["connect_args"]["prepare_threshold"] is None
    assert (mock_engine, "begin") in listeners
