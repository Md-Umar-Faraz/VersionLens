"""Real pgvector tests, offline after provisioning; never auto-start a database."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from embedding_support import PROFILE, FakeProvider, make_chunks
from sqlalchemy import event, func, inspect, select
from sqlalchemy.exc import IntegrityError

from app.database.contracts import CorpusNotFound, MetadataConflict, StorageError
from app.database.postgres import PostgresVectorRepository
from app.database.schema import cache, chunks, corpora, members, metadata
from app.retrieval.semantic import SemanticSearch
from app.services.embeddings.models import EmbeddingProfile
from app.services.indexing import IndexingService

pytestmark = pytest.mark.postgres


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


def test_real_database_readiness_reflects_live_migration_state(database, monkeypatch):
    from app.core.config import Settings
    from app.database.health import check_database_readiness

    engine, config = database

    class NonClosingEngine:
        def connect(self):
            return engine.connect()

        def dispose(self):
            pass

    monkeypatch.setattr(
        "app.database.health.create_database_engine", lambda _settings: NonClosingEngine()
    )
    settings = Settings(
        _env_file=None,
        database_url="postgresql+psycopg://user:pw@127.0.0.1:5432/versionlens_test",
    )
    ready = check_database_readiness(settings)
    assert ready.database_status == "ready"
    assert ready.pgvector_status == "ready"
    assert ready.pgvector_version is not None
    assert ready.migrations_status == "ready"
    assert ready.current_revision == "0002"
    assert ready.expected_revision == "0002"

    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.downgrade(config, "0001")
    outdated = check_database_readiness(settings)
    assert outdated.database_status == "ready"
    assert outdated.pgvector_status == "ready"
    assert outdated.migrations_status == "outdated"
    assert outdated.current_revision == "0001"
    assert outdated.expected_revision == "0002"

    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")


def test_real_failed_publication_preserves_existing_ready_corpus(database):
    from datetime import UTC, datetime

    from app.database.catalog import PostgresCorpusCatalog
    from app.ingestion import ChunkingConfig, DocumentChunker, DocumentMetadata
    from app.ingestion.models import Documentation, DocumentBlock
    from app.services.embeddings.models import digest

    def make_doc_chunks(url: str, body: str):
        doc = Documentation(
            url,
            url,
            "Guide",
            "text/markdown",
            digest(body),
            datetime(2026, 1, 1, tzinfo=UTC),
            (DocumentBlock("text", body, url),),
        )
        return DocumentChunker(ChunkingConfig(max_chars=800, overlap_chars=80)).chunk(
            doc, DocumentMetadata(library_name="example", version="1.0")
        )

    engine, _ = database
    provider, repo = FakeProvider(), PostgresVectorRepository(engine)
    service = IndexingService(provider, repo)
    legacy_scope = service.index(make_doc_chunks("https://docs.example/a", "Legacy"), revision="v1")
    assert legacy_scope is not None

    # Failed validation (insufficient documents or missing URL) preserves legacy_scope intact.
    with pytest.raises(ValueError, match="at least 2 documents"):
        service.index(
            make_doc_chunks("https://docs.example/a", "Clean A"),
            revision="v2-clean",
            expected_source_urls=["https://docs.example/a", "https://docs.example/b"],
            min_documents=2,
        )
    with pytest.raises(ValueError, match="missing expected source URLs"):
        service.index(
            make_doc_chunks("https://docs.example/a", "Clean A"),
            revision="v2-clean",
            expected_source_urls=["https://docs.example/a", "https://docs.example/b"],
            min_documents=1,
        )
    assert PostgresCorpusCatalog(engine).list_ready() == [legacy_scope]

    # Additive clean publication alongside legacy_scope preserves both ready corpora.
    clean_chunks = (
        *make_doc_chunks("https://docs.example/a", "Clean A"),
        *make_doc_chunks("https://docs.example/b", "Clean B"),
    )
    clean_scope = service.index(
        clean_chunks,
        revision="v2-clean",
        expected_source_urls=["https://docs.example/a", "https://docs.example/b"],
        min_documents=2,
        min_chunks=2,
    )
    assert clean_scope is not None and clean_scope != legacy_scope
    ready = PostgresCorpusCatalog(engine).list_ready()
    assert set(ready) == {legacy_scope, clean_scope}


def test_real_pgbouncer_mode_transaction_local_timeouts_and_reuse(database):
    import os

    from sqlalchemy import text

    from app.core.config import Settings
    from app.database.connection import create_database_engine

    _schema_engine, _ = database
    test_url = os.environ["VERSIONLENS_TEST_DATABASE_URL"]
    settings = Settings(
        _env_file=None,
        database_url=test_url,
        database_pgbouncer=True,
        database_statement_timeout_ms=4321,
        database_pool_size=1,
        database_max_overflow=0,
    )
    pgb_engine = create_database_engine(settings)
    try:
        # 1. Implicit autobegin transaction via connect() + rollback()
        with pgb_engine.connect() as conn:
            assert conn.scalar(text("SHOW statement_timeout")) == "4321ms"
            assert conn.scalar(text("SHOW lock_timeout")) == "4321ms"
            conn.rollback()

        # 2. Reused connection with explicit transaction via begin() + commit()
        with pgb_engine.begin() as conn:
            assert conn.scalar(text("SHOW statement_timeout")) == "4321ms"
            assert conn.scalar(text("SHOW lock_timeout")) == "4321ms"

        # 3. Verify SET LOCAL resets cleanly at transaction end and cannot leak
        # when the underlying pooled DBAPI connection is reused outside begin().
        raw_conn = pgb_engine.raw_connection()
        try:
            with raw_conn.cursor() as cur:
                cur.execute("SHOW statement_timeout")
                leaked_stmt = cur.fetchone()[0]
                cur.execute("SHOW lock_timeout")
                leaked_lock = cur.fetchone()[0]
            raw_conn.commit()
        finally:
            raw_conn.close()
        assert leaked_stmt != "4321ms"
        assert leaked_lock != "4321ms"

        # 4. Sequential autobegin transactions on the same Connection + SQL error rollback.
        with pgb_engine.connect() as conn:
            assert conn.scalar(text("SHOW statement_timeout")) == "4321ms"
            conn.commit()
            assert conn.scalar(text("SHOW statement_timeout")) == "4321ms"
            conn.rollback()
            assert conn.scalar(text("SHOW lock_timeout")) == "4321ms"
    finally:
        pgb_engine.dispose()
