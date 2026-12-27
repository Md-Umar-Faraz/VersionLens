"""Offline catalog SQL/HTTP checks. SQLite holds only relational test projections.

Production schema, vector operations and PostgreSQL migration execution are not
emulated here; the actual catalog SELECT runs over deterministic stored rows.
"""

from unittest.mock import Mock

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import Column, Integer, MetaData, String, Table, create_engine, delete, update
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import OperationalError
from sqlalchemy.pool import StaticPool

from app.api.corpora import get_corpus_catalog
from app.core.config import Settings
from app.database import schema
from app.database.catalog import PostgresCorpusCatalog, catalog_statement
from app.database.contracts import CorpusScope, StorageError
from app.main import create_app


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def database():
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    metadata = MetaData()
    tables = {}
    for original in (
        schema.corpora,
        schema.profiles,
        schema.members,
        schema.chunks,
        schema.documents,
        schema.cache,
    ):
        tables[original.name] = Table(
            original.name,
            metadata,
            *[
                Column(
                    column.name,
                    Integer if column.name == "dimension" else String,
                    primary_key=column.primary_key,
                )
                for column in original.columns
            ],
        )
    metadata.create_all(engine)
    adapter = Mock()
    adapter.dialect.name = "postgresql"
    adapter.connect.side_effect = engine.connect
    yield engine, tables, PostgresCorpusCatalog(adapter)
    engine.dispose()


def seed(database, number=1, *, state="ready", member_count=2, version=None, revision="r1"):
    engine, tables, _ = database
    scope = CorpusScope(
        library_name=f"library-{number}" if version is None else "python",
        version=f"{number}.0" if version is None else version,
        corpus_id="corpus_" + f"{number:064x}",
        profile_id="profile_" + f"{number:064x}",
    )
    with engine.begin() as connection:
        connection.execute(
            tables["embedding_profiles"].insert(),
            {
                "profile_id": scope.profile_id,
                "dimension": 384,
            },
        )
        connection.execute(
            tables["corpora"].insert(),
            {
                **scope.model_dump(),
                "state": state,
                "revision": revision,
                "manifest_hash": "a" * 64,
            },
        )
        for index in range(member_count):
            document_id = f"doc-{number}-{index}"
            chunk_id = f"chunk-{number}-{index}"
            content_hash = f"hash-{number}-{index}"
            association = {
                "document_id": document_id,
                "library_name": scope.library_name,
                "version": scope.version,
            }
            connection.execute(tables["documents"].insert(), association)
            connection.execute(
                tables["chunks"].insert(),
                {
                    **association,
                    "chunk_id": chunk_id,
                    "content_hash": content_hash,
                },
            )
            connection.execute(
                tables["embedding_cache"].insert(),
                {
                    "profile_id": scope.profile_id,
                    "content_hash": content_hash,
                    "dimension": 384,
                },
            )
            connection.execute(
                tables["corpus_chunks"].insert(),
                {
                    **scope.model_dump(),
                    "document_id": document_id,
                    "chunk_id": chunk_id,
                    "content_hash": content_hash,
                },
            )
    return scope


def test_ready_scopes_have_exact_associations_and_no_duplicates(database):
    second = seed(database, 2)
    first = seed(database, 1)
    assert database[2].list_ready() == [first, second]


def test_empty_catalog(database):
    assert database[2].list_ready() == []


@pytest.mark.parametrize("state,member_count", [("pending", 2), ("ready", 0), ("pending", 0)])
def test_nonready_or_empty_corpus_excluded(database, state, member_count):
    seed(database, state=state, member_count=member_count)
    assert database[2].list_ready() == []


@pytest.mark.parametrize("table", ["embedding_profiles", "documents", "chunks", "embedding_cache"])
def test_missing_dependency_excludes_entire_corpus(database, table):
    seed(database)
    engine, tables, repo = database
    # For per-member records, leave one complete member in place: it must not hide
    # a broken one. The profile itself is shared by all members.
    target = tables[table]
    key = list(target.primary_key.columns)[-1]
    with engine.begin() as connection:
        value = connection.execute(target.select()).first()._mapping[key.name]
        connection.execute(delete(target).where(key == value))
    assert repo.list_ready() == []


@pytest.mark.parametrize(
    "table,column,value",
    [
        ("corpus_chunks", "library_name", "wrong-library"),
        ("corpus_chunks", "version", "9.0"),
        ("corpus_chunks", "profile_id", "profile_" + "f" * 64),
        ("chunks", "document_id", "wrong-document"),
        ("chunks", "content_hash", "wrong-hash"),
        ("documents", "version", "9.0"),
        ("embedding_cache", "dimension", 768),
    ],
)
def test_mismatched_associations_excluded(database, table, column, value):
    seed(database)
    engine, tables, repo = database
    with engine.begin() as connection:
        connection.execute(update(tables[table]).values({column: value}))
    assert repo.list_ready() == []


def test_postgresql_query_is_read_only_parameterized_and_ordered():
    compiled = catalog_statement().compile(dialect=postgresql.dialect())
    sql = str(compiled)
    assert sql.startswith("SELECT ") and "ORDER BY" in sql
    assert "ready" not in sql and "ready" in compiled.params.values()
    assert "corpora.state =" in sql


def test_database_failure_is_sanitized():
    engine = Mock()
    engine.dialect.name = "postgresql"
    engine.connect.side_effect = OperationalError("private SQL", {}, Exception("secret"))
    with pytest.raises(StorageError, match="^Corpus catalog read failed$"):
        PostgresCorpusCatalog(engine).list_ready()


def test_invalid_stored_scope_fails_closed(database):
    seed(database)
    engine, tables, repo = database
    with engine.begin() as connection:
        for table in ("corpora", "corpus_chunks", "chunks", "documents"):
            connection.execute(update(tables[table]).values(version="latest"))
    with pytest.raises(StorageError):
        repo.list_ready()


@pytest.mark.anyio
@pytest.mark.parametrize("populated", [False, True])
async def test_api_returns_scopes_accepted_by_answer_contract(database, populated, monkeypatch):
    from app.api.answers import AnswerRequest

    expected = [seed(database)] if populated else []
    builder = Mock(side_effect=AssertionError("Answer dependencies must stay lazy"))
    monkeypatch.setattr("app.api.dependencies.AnswerRuntime._build", builder)
    app = create_app(Settings(_env_file=None))
    app.dependency_overrides[get_corpus_catalog] = lambda: database[2]
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1/corpora")
        assert response.status_code == 200
        assert response.json() == [scope.model_dump() for scope in expected]
        for item in response.json():
            assert AnswerRequest(question="How?", scope=item).scope in expected
        spec = (await client.get("/openapi.json")).json()
        contract = spec["paths"]["/api/v1/corpora"]["get"]["responses"]["200"]
        assert contract["content"]["application/json"]["schema"]["items"] == {
            "$ref": "#/components/schemas/CorpusScope"
        }
    builder.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["unconfigured", "connection", "construction"])
async def test_api_database_failure_is_503_and_engine_is_disposed(monkeypatch, failure):
    configured = failure != "unconfigured"
    settings = Settings(
        _env_file=None,
        database_url="postgresql+psycopg://user:secret@localhost/test" if configured else None,
    )
    engine = Mock()
    engine.dialect.name = "postgresql"
    error = OperationalError("private SQL", {}, Exception("secret"))
    engine.connect.side_effect = error
    factory = Mock(return_value=engine, side_effect=error if failure == "construction" else None)
    monkeypatch.setattr("app.main.create_database_engine", factory)
    monkeypatch.setattr("app.api.corpora.create_database_engine", factory)
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/api/v1/corpora")
    assert response.status_code == 503
    assert response.json() == {
        "detail": {
            "code": "catalog_unavailable",
            "message": "Ready corpus catalog is unavailable",
        }
    }
    if failure == "connection":
        engine.dispose.assert_called_once_with()
    elif failure == "unconfigured":
        factory.assert_not_called()


@pytest.mark.anyio
async def test_request_owned_engine_disposed_after_success(monkeypatch, database):
    scope = seed(database)
    engine = database[2].engine
    factory = Mock(return_value=engine)
    monkeypatch.setattr("app.api.corpora.create_database_engine", factory)
    app = create_app(
        Settings(
            _env_file=None,
            database_url="postgresql+psycopg://user:secret@localhost/test",
        )
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/api/v1/corpora")).json() == [scope.model_dump()]
    engine.dispose.assert_called_once_with()


@pytest.mark.anyio
async def test_revisions_endpoint_distinguishes_clean_vs_legacy_and_prefers_newest(database):
    legacy = seed(
        database,
        1,
        version="3.13.18",
        revision="python-3.13.18-asyncio-overview800-80-task700-70-v1",
        member_count=2,
    )
    clean = seed(
        database,
        2,
        version="3.13.18",
        revision="python-3.13.18-asyncio-overview800-80-task700-70-clean-v2",
        member_count=2,
    )
    partial_legacy = seed(
        database,
        3,
        version="3.13.18",
        revision="stage2-saved-asyncio-2026-10-30",
        member_count=1,
    )
    app = create_app(Settings(_env_file=None))
    app.dependency_overrides[get_corpus_catalog] = lambda: database[2]
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        scopes_res = await client.get("/api/v1/corpora")
        revs_res = await client.get("/api/v1/corpora/revisions")
    assert scopes_res.status_code == 200
    assert {item["corpus_id"] for item in scopes_res.json()} == {
        legacy.corpus_id,
        clean.corpus_id,
        partial_legacy.corpus_id,
    }
    assert revs_res.status_code == 200
    payload = revs_res.json()
    assert [item["scope"]["corpus_id"] for item in payload] == [
        clean.corpus_id,
        legacy.corpus_id,
        partial_legacy.corpus_id,
    ]
    assert payload[0]["clean_parser"] is True and payload[0]["preferred"] is True
    assert payload[1]["clean_parser"] is False and payload[1]["preferred"] is False
    assert payload[2]["clean_parser"] is False and payload[2]["preferred"] is False
    assert payload[0]["document_count"] == 2 and payload[0]["chunk_count"] == 2
    assert payload[2]["document_count"] == 1 and payload[2]["chunk_count"] == 1
