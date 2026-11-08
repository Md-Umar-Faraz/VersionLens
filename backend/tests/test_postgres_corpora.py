"""Catalog checks against the shared, explicitly provisioned PostgreSQL fixture."""

import pytest
from embedding_support import PROFILE, FakeProvider, make_chunks
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, event, func, select, update
from sqlalchemy.exc import IntegrityError

from app.api.answers import AnswerRequest
from app.api.corpora import get_corpus_catalog
from app.core.config import Settings
from app.database.catalog import PostgresCorpusCatalog
from app.database.contracts import CorpusScope
from app.database.postgres import PostgresVectorRepository
from app.database.schema import cache, chunks, corpora, members
from app.main import create_app
from app.services.embeddings.models import EmbeddingProfile
from app.services.indexing import IndexingService

pytestmark = pytest.mark.postgres


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_empty_catalog(database):
    engine, _ = database
    assert PostgresCorpusCatalog(engine).list_ready() == []


def test_published_multichunk_corpus_is_unique_after_reindexing(database):
    engine, _ = database
    service = IndexingService(FakeProvider(), PostgresVectorRepository(engine))
    data = (*make_chunks("async await"), *make_chunks("thread executor"))
    scope = service.index(data, revision="catalog-r1")
    assert service.index(data, revision="catalog-r1") == scope
    with engine.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(members)) == 2
        assert connection.scalar(select(func.count()).select_from(cache)) == 2
        assert connection.scalar(select(corpora.c.state)) == "ready"
    assert PostgresCorpusCatalog(engine).list_ready() == [scope]


def test_multiple_scopes_preserve_exact_associations(database):
    engine, _ = database
    repository = PostgresVectorRepository(engine)
    service = IndexingService(FakeProvider(), repository)
    expected = [
        service.index(make_chunks(version=version, library=library), revision=revision)
        for version, library, revision in [
            ("1.0", "example", "r1"),
            ("2.0", "example", "r1"),
            ("1.0", "other", "r1"),
            ("1.0", "example", "r2"),
        ]
    ]
    profile = EmbeddingProfile(
        **(PROFILE.model_dump() | {"dimension": 4, "implementation": "catalog-other"})
    )
    expected.append(
        IndexingService(FakeProvider(profile), repository).index(make_chunks(), revision="r1")
    )
    actual = PostgresCorpusCatalog(engine).list_ready()
    assert actual == sorted(expected, key=lambda s: (s.library_name, s.version, s.corpus_id))
    assert len({scope.corpus_id for scope in actual}) == len(expected)
    for scope in actual:
        assert CorpusScope.model_validate(scope.model_dump()) == scope


@pytest.mark.parametrize("state,empty", [("pending", False), ("pending", True), ("ready", True)])
def test_pending_or_empty_corpus_excluded(database, state, empty):
    engine, _ = database
    service = IndexingService(FakeProvider(), PostgresVectorRepository(engine))
    retained = service.index(make_chunks(version="1.0"), revision="r1")
    excluded = service.index(make_chunks(version="2.0"), revision="r1")
    # Only test-owned rows are altered; no constraints are disabled.
    with engine.begin() as connection:
        connection.execute(
            update(corpora).where(corpora.c.corpus_id == excluded.corpus_id).values(state=state)
        )
        if empty:
            connection.execute(delete(members).where(members.c.corpus_id == excluded.corpus_id))
    assert PostgresCorpusCatalog(engine).list_ready() == [retained]


def test_uncommitted_publication_is_invisible_to_catalog(database):
    engine, _ = database
    catalog = PostgresCorpusCatalog(engine)
    observations = []

    def observe(connection, cursor, statement, parameters, context, executemany):
        if statement.startswith("UPDATE corpora SET"):
            # The writer has set ready, but its publication is still uncommitted.
            assert connection.scalar(select(corpora.c.state)) == "ready"
            observations.append(catalog.list_ready())

    event.listen(engine, "after_cursor_execute", observe)
    try:
        scope = IndexingService(FakeProvider(), PostgresVectorRepository(engine)).index(
            make_chunks(), revision="r1"
        )
    finally:
        event.remove(engine, "after_cursor_execute", observe)
    assert observations == [[]]
    assert catalog.list_ready() == [scope]


@pytest.mark.anyio
@pytest.mark.parametrize("populated", [False, True])
async def test_http_catalog_uses_postgresql_and_matches_scope_contract(database, populated):
    engine, _ = database
    expected = []
    if populated:
        expected.append(
            IndexingService(FakeProvider(), PostgresVectorRepository(engine)).index(
                make_chunks(), revision="r1"
            )
        )
    application = create_app(Settings(_env_file=None))
    application.dependency_overrides[get_corpus_catalog] = lambda: PostgresCorpusCatalog(engine)
    async with application.router.lifespan_context(application):
        async with AsyncClient(
            transport=ASGITransport(app=application), base_url="http://test"
        ) as client:
            response = await client.get("/api/v1/corpora")
    assert response.status_code == 200
    assert response.json() == [scope.model_dump() for scope in expected]
    for item, scope in zip(response.json(), expected, strict=True):
        assert CorpusScope.model_validate(item) == scope
        assert AnswerRequest(question="How?", scope=item).scope == scope
    assert application.state.answer_runtime.service is None
    assert application.state.answer_runtime.engine is None


@pytest.mark.parametrize(
    "violation", ["library_name", "version", "profile_id", "dimension", "chunk"]
)
def test_constraints_reject_incomplete_or_mismatched_membership(database, violation):
    engine, _ = database
    scope = IndexingService(FakeProvider(), PostgresVectorRepository(engine)).index(
        make_chunks(), revision="r1"
    )
    if violation == "dimension":
        statement = update(cache).values(dimension=4)
    elif violation == "chunk":
        statement = delete(chunks)
    else:
        value = {
            "library_name": "wrong-library",
            "version": "9.0",
            "profile_id": "profile_" + "0" * 64,
        }[violation]
        statement = update(members).values({violation: value})
    with pytest.raises(IntegrityError), engine.begin() as connection:
        connection.execute(statement)
    # The failed write rolls back; the published scope remains usable and unchanged.
    assert PostgresCorpusCatalog(engine).list_ready() == [scope]
