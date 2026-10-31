"""Real pgvector tests, offline after provisioning; never auto-start a database."""

import os
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from embedding_support import PROFILE, FakeProvider, make_chunks
from sqlalchemy import create_engine, event, func, inspect, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError

from app.database.contracts import CorpusNotFound, MetadataConflict, StorageError
from app.database.postgres import PostgresVectorRepository
from app.database.schema import cache, chunks, corpora, members, metadata
from app.retrieval.semantic import SemanticSearch
from app.services.embeddings.models import EmbeddingProfile
from app.services.indexing import IndexingService

pytestmark = pytest.mark.postgres


@pytest.fixture
def database():
    value = os.environ.get("VERSIONLENS_TEST_DATABASE_URL")
    if not value:
        pytest.skip("Set VERSIONLENS_TEST_DATABASE_URL to a dedicated PostgreSQL *_test database")
    url = make_url(value)
    if url.drivername != "postgresql+psycopg" or not (url.database or "").endswith("_test"):
        pytest.fail("Integration tests require postgresql+psycopg and a dedicated *_test database")
    schema = "versionlens_test_" + uuid.uuid4().hex
    admin = create_engine(url, hide_parameters=True, connect_args={"connect_timeout": 5})
    with admin.begin() as connection:
        assert connection.scalar(text("SELECT extversion FROM pg_extension WHERE extname='vector'"))
        connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_engine(
        url,
        hide_parameters=True,
        pool_size=4,
        max_overflow=0,
        connect_args={
            "connect_timeout": 5,
            "options": f"-c search_path={schema},public "
            "-c statement_timeout=15000 -c lock_timeout=10000",
        },
    )
    config = Config(str(Path(__file__).parents[1] / "alembic.ini"))
    try:
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
        yield engine, config
    finally:
        engine.dispose()
        # Only the random schema created by this fixture is eligible for cleanup.
        try:
            assert re.fullmatch(r"versionlens_test_[0-9a-f]{32}", schema)
            with admin.begin() as connection:
                connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        finally:
            admin.dispose()


def test_real_persistence_idempotency_and_cosine_search(database):
    engine, _ = database
    provider = FakeProvider()
    repo = PostgresVectorRepository(engine)
    data = (*make_chunks("async async async"), *make_chunks("thread thread"))
    scope = IndexingService(provider, repo).index(data, revision="r1")
    assert IndexingService(provider, repo).index(data, revision="r1") == scope
    assert len(provider.calls) == 1
    # Close pooled connections and construct another repository to prove persistence.
    engine.dispose()
    fresh = PostgresVectorRepository(engine)
    hits = SemanticSearch(provider, fresh).search("async async async", scope)
    assert hits[0].chunk.content == "async async async" and hits[0].score == pytest.approx(
        1.0, abs=1e-6
    )
    assert {h.chunk for h in hits} == set(data)
    with engine.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(chunks)) == 2
        assert connection.scalar(select(func.count()).select_from(members)) == 2


def test_real_version_library_corpus_and_profile_isolation(database):
    engine, _ = database
    repo = PostgresVectorRepository(engine)
    provider = FakeProvider()
    scopes = [
        IndexingService(provider, repo).index(make_chunks(version=v, library=library), revision=r)
        for v, library, r in [
            ("1.0", "example", "r1"),
            ("2.0", "example", "r1"),
            ("1.0", "other", "r1"),
            ("1.0", "example", "r2"),
        ]
    ]
    for scope in scopes:
        hits = SemanticSearch(provider, repo).search("async", scope)
        assert len(hits) == 1 and hits[0].scope == scope
        assert (hits[0].chunk.version, hits[0].chunk.library_name) == (
            scope.version,
            scope.library_name,
        )
    other = FakeProvider(
        EmbeddingProfile(**(PROFILE.model_dump() | {"dimension": 4, "implementation": "other"}))
    )
    other_scope = IndexingService(other, repo).index(make_chunks(), revision="r1")
    assert SemanticSearch(other, repo).search("async", other_scope)
    # Mixed dimensions in the same physical table must not affect this query.
    assert SemanticSearch(provider, repo).search("async", scopes[0])
    wrong = type(scopes[0])(**(scopes[0].model_dump() | {"version": "2.0"}))
    with pytest.raises(CorpusNotFound):
        repo.search(wrong, PROFILE, (1.0, 0.0, 0.0), 5)


def test_real_content_cache_reuse_across_versions(database):
    engine, _ = database
    provider, repo = FakeProvider(), PostgresVectorRepository(engine)
    service = IndexingService(provider, repo)
    service.index(make_chunks(version="1.0"), revision="r1")
    service.index(make_chunks(version="2.0"), revision="r1")
    assert len(provider.calls) == 1
    with engine.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(cache)) == 1
        assert connection.scalar(select(func.count()).select_from(members)) == 2


def test_real_failure_mid_transaction_rolls_back_every_table(database):
    engine, _ = database

    def fail(connection, cursor, statement, parameters, context, executemany):
        if statement.startswith("INSERT INTO corpus_chunks"):
            raise IntegrityError("simulated insert", {}, Exception("test failure"))

    event.listen(engine, "before_cursor_execute", fail)
    try:
        with pytest.raises(StorageError, match="rolled back"):
            IndexingService(FakeProvider(), PostgresVectorRepository(engine)).index(
                make_chunks(), revision="r1"
            )
    finally:
        event.remove(engine, "before_cursor_execute", fail)
    with engine.connect() as connection:
        for table in metadata.sorted_tables:
            assert connection.scalar(select(func.count()).select_from(table)) == 0


def test_real_uncommitted_corpus_is_invisible(database):
    engine, _ = database
    observed = []

    def observe(connection, cursor, statement, parameters, context, executemany):
        if statement.startswith("UPDATE corpora SET"):
            with engine.connect() as reader:
                observed.append(reader.scalar(select(func.count()).select_from(corpora)))

    event.listen(engine, "before_cursor_execute", observe)
    try:
        IndexingService(FakeProvider(), PostgresVectorRepository(engine)).index(
            make_chunks(), revision="r1"
        )
    finally:
        event.remove(engine, "before_cursor_execute", observe)
    assert observed == [0]


def test_real_concurrent_publication_is_idempotent(database):
    engine, _ = database
    data = make_chunks()

    def publish(_):
        return IndexingService(FakeProvider(), PostgresVectorRepository(engine)).index(
            data, revision="r1"
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        scopes = list(pool.map(publish, range(2)))
    assert scopes[0] == scopes[1]
    with engine.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(corpora)) == 1
        assert connection.scalar(select(func.count()).select_from(cache)) == 1


def test_real_immutable_chunk_conflict_rolls_back_new_corpus(database):
    engine, _ = database
    service = IndexingService(FakeProvider(), PostgresVectorRepository(engine))
    data = make_chunks()
    scope = service.index(data, revision="r1")
    with pytest.raises(MetadataConflict):
        service.index([replace(data[0], heading_path=("changed",))], revision="r2")
    with engine.connect() as connection:
        assert connection.scalars(select(corpora.c.corpus_id)).all() == [scope.corpus_id]


@pytest.mark.parametrize(
    "column,value",
    [("version", "2.0"), ("library_name", "other"), ("profile_id", "profile_" + "0" * 64)],
)
def test_real_foreign_keys_reject_wrong_membership(database, column, value):
    engine, _ = database
    scope = IndexingService(FakeProvider(), PostgresVectorRepository(engine)).index(
        make_chunks(), revision="r1"
    )
    with pytest.raises(IntegrityError), engine.begin() as connection:
        connection.execute(
            members.update().where(members.c.corpus_id == scope.corpus_id).values(**{column: value})
        )


def test_real_vector_dimension_constraint(database):
    engine, _ = database
    IndexingService(FakeProvider(), PostgresVectorRepository(engine)).index(
        make_chunks(), revision="r1"
    )
    with pytest.raises(IntegrityError), engine.begin() as connection:
        connection.execute(cache.update().values(embedding=[1.0, 0.0]))


def test_real_migration_roundtrip_and_schema_consistency(database):
    engine, config = database
    with engine.begin() as connection:
        assert not compare_metadata(MigrationContext.configure(connection), metadata)
        config.attributes["connection"] = connection
        command.downgrade(config, "base")
        assert inspect(connection).get_table_names() == ["alembic_version"]
        command.upgrade(config, "head")
        assert set(inspect(connection).get_table_names()) == set(metadata.tables) | {
            "alembic_version"
        }
