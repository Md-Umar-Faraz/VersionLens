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
from app.database.postgres import PostgresVectorRepository, keyword_statement, search_statement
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
