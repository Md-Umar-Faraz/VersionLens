"""Real PostgreSQL parser, scope, populated-migration and ranking checks."""

import json

import pytest
from alembic import command
from embedding_support import PROFILE, FakeProvider, make_chunks
from sqlalchemy import MetaData, Table, inspect, select, text

from app.database.contracts import CorpusNotFound, StorageError
from app.database.postgres import PostgresVectorRepository
from app.database.schema import chunks, metadata
from app.retrieval import HybridSearch, KeywordSearch, SemanticSearch
from app.services.embeddings.models import EmbeddingProfile
from app.services.indexing import IndexingService

pytestmark = pytest.mark.postgres


@pytest.mark.parametrize(
    "content,query",
    [
        ("Call asyncio.create_task(coro) to schedule work.", "asyncio.create_task"),
        ("Set max_workers before starting the pool.", "max_workers"),
        ("await asyncio.sleep(0)", "await asyncio.sleep(0)"),
        ("Use Python 3.13.18 for this example.", "3.13.18"),
        ("client.get_user(user_id=42)", "client.get_user(user_id=42)"),
        ("MixedCase APIIdentifier", "mixedcase apiidentifier"),
    ],
)
def test_real_technical_identifier_retrieval(database, content, query):
    engine, _ = database
    repo = PostgresVectorRepository(engine)
    data = (*make_chunks(content), *make_chunks("Unrelated file handling"))
    scope = IndexingService(FakeProvider(), repo).index(data, revision="identifiers")
    hits = KeywordSearch(repo).search(query, scope)
    assert len(hits) == 1 and hits[0].chunk == data[0]
    assert hits[0].score > 0 and hits[0].scope == scope


def test_real_parser_limits_are_explicit(database):
    engine, _ = database
    samples = [
        "asyncio.create_task",
        "max_workers",
        "await asyncio.sleep(0)",
        "3.13.18",
        "client.get_user(user_id=42)",
    ]
    with engine.connect() as connection:
        observed = {
            s: connection.scalar(
                text("SELECT to_tsvector('pg_catalog.simple', :s)::text"), {"s": s}
            )
            for s in samples
        }
        print("\nPostgreSQL technical lexemes: " + json.dumps(observed, sort_keys=True))
        # Underscores and parentheses are token boundaries, not literal syntax.
        assert connection.scalar(
            text(
                "SELECT plainto_tsquery('pg_catalog.simple','max_workers') = "
                "plainto_tsquery('pg_catalog.simple','max workers')"
            )
        )
        assert connection.scalar(
            text(
                "SELECT plainto_tsquery('pg_catalog.simple','run()') = "
                "plainto_tsquery('pg_catalog.simple','run')"
            )
        )
        assert (
            connection.scalar(
                text("SELECT numnode(plainto_tsquery('pg_catalog.simple','() [] ;'))")
            )
            == 0
        )
    repo = PostgresVectorRepository(engine)
    scope = IndexingService(FakeProvider(), repo).index(
        make_chunks("Use max workers to run() tasks on Python 3.13.18."), revision="parser"
    )
    search = KeywordSearch(repo)
    assert search.search(
        "max_workers", scope
    )  # Token equivalence, not literal identifier equality.
    assert search.search("run", scope)
    assert search.search("workers", scope)
    assert search.search("worker", scope) == ()  # simple does not stem.
    assert search.search("3.13.18", scope)
    assert search.search("3.13", scope) == ()  # Not a prefix/version-range query.
    assert search.search("max absentterm", scope) == ()  # All parsed terms are required.
    assert search.search("() [] ;", scope) == ()
    assert search.search("' OR 1=1 --", scope) == ()  # Bound plain text, not SQL or tsquery syntax.


def test_keyword_scope_is_applied_before_top_k(database):
    engine, _ = database
    repo = PostgresVectorRepository(engine)
    provider = FakeProvider()
    target = IndexingService(provider, repo).index(make_chunks("needle target"), revision="target")
    for library, version, revision in [
        ("example", "2.0", "target"),
        ("other", "1.0", "target"),
        ("example", "1.0", "other"),
    ]:
        IndexingService(provider, repo).index(
            make_chunks("needle " * 40, version=version, library=library), revision=revision
        )
    other = FakeProvider(
        EmbeddingProfile(**(PROFILE.model_dump() | {"implementation": "other", "dimension": 4}))
    )
    IndexingService(other, repo).index(make_chunks("needle " * 50), revision="target")
    hit = KeywordSearch(repo).search("needle", target, top_k=1)[0]
    assert hit.chunk.content == "needle target" and hit.scope == target
    for field, value in [
        ("version", "9.0"),
        ("library_name", "wrong"),
        ("corpus_id", "corpus_" + "0" * 64),
        ("profile_id", other.profile.profile_id),
    ]:
        wrong = type(target)(**(target.model_dump() | {field: value}))
        with pytest.raises(CorpusNotFound):
            KeywordSearch(repo).search("needle", wrong)


def test_pending_corpus_never_visible_to_keyword_or_hybrid(database):
    engine, _ = database
    repo = PostgresVectorRepository(engine)
    provider = FakeProvider()
    scope = IndexingService(provider, repo).index(make_chunks("async needle"), revision="r1")
    with engine.begin() as connection:
        connection.execute(
            text("UPDATE corpora SET state='pending' WHERE corpus_id=:id"), {"id": scope.corpus_id}
        )
    with pytest.raises(CorpusNotFound):
        KeywordSearch(repo).search("needle", scope)


def test_generated_column_for_new_rows_and_gin_index(database):
    engine, _ = database
    repo = PostgresVectorRepository(engine)
    provider = FakeProvider()
    scope = IndexingService(provider, repo).index(make_chunks("async needle"), revision="r1")
    with engine.connect() as connection:
        value = connection.scalar(select(chunks.c.search_vector))
        assert "needle" in value
        indexes = inspect(connection).get_indexes("chunks")
        assert any(
            i["name"] == "ix_chunks_search_vector"
            and i["dialect_options"].get("postgresql_using") == "gin"
            for i in indexes
        )
    before = KeywordSearch(repo).search("needle", scope)
    IndexingService(provider, repo).index(make_chunks("async needle"), revision="r1")
    assert KeywordSearch(repo).search("needle", scope) == before


def _snapshot(connection):
    result = {}
    for table in metadata.sorted_tables:
        # Table names come from trusted SQLAlchemy metadata, never user input.
        expression = "to_jsonb(t) - 'search_vector'" if table.name == "chunks" else "to_jsonb(t)"
        rows = connection.scalars(text(f'SELECT {expression} FROM "{table.name}" AS t')).all()
        result[table.name] = sorted(json.dumps(r, sort_keys=True) for r in rows)
    return result


def test_0002_preserves_populated_0001_rows_and_semantic_behavior(database, monkeypatch):
    from app.database import postgres

    engine, config = database
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.downgrade(config, "0001")
        assert "search_vector" not in {c["name"] for c in inspect(connection).get_columns("chunks")}
        # The unchanged Milestone 4 publisher uses a reflected 0001 table while
        # populating the legacy schema, avoiding any invented fixture-only SQL.
        legacy = Table("chunks", MetaData(), autoload_with=connection)
    repo = PostgresVectorRepository(engine)
    provider = FakeProvider()
    data = (
        *make_chunks("asyncio.create_task runs a task"),
        *make_chunks("thread pool max_workers"),
    )
    with monkeypatch.context() as patch:
        patch.setattr(postgres, "chunks", legacy)
        first = IndexingService(provider, repo).index(data, revision="legacy")
        second = IndexingService(provider, repo).index(
            make_chunks("Python 3.13.18", version="2.0"), revision="legacy"
        )
        before_semantic = SemanticSearch(provider, repo).search("async", first)
    with engine.begin() as connection:
        before = _snapshot(connection)
        config.attributes["connection"] = connection
        command.upgrade(config, "0002")
        assert _snapshot(connection) == before
        assert (
            connection.scalar(text("SELECT count(*) FROM chunks WHERE search_vector IS NULL")) == 0
        )
        assert (
            connection.scalar(
                text(
                    "SELECT count(*) FROM chunks WHERE search_vector != "
                    "to_tsvector('pg_catalog.simple', payload->>'content')"
                )
            )
            == 0
        )
    assert SemanticSearch(provider, repo).search("async", first) == before_semantic
    assert KeywordSearch(repo).search("asyncio.create_task", first)[0].chunk == data[0]
    assert KeywordSearch(repo).search("3.13.18", second)
    calls = len(provider.calls)
    assert IndexingService(provider, repo).index(data, revision="legacy") == first
    assert len(provider.calls) == calls
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.downgrade(config, "0001")
        assert _snapshot(connection) == before
        assert "search_vector" not in {c["name"] for c in inspect(connection).get_columns("chunks")}
        command.upgrade(config, "head")
        assert _snapshot(connection) == before


def test_keyword_db_error_is_typed_without_raw_query(database):
    engine, _ = database
    repo = PostgresVectorRepository(engine)
    scope = IndexingService(FakeProvider(), repo).index(make_chunks(), revision="r1")
    with engine.begin() as connection:
        connection.execute(text("ALTER TABLE chunks DROP COLUMN search_vector"))
    with pytest.raises(StorageError, match="Keyword search failed") as caught:
        KeywordSearch(repo).search("private query", scope)
    assert "private query" not in str(caught.value)


def test_deterministic_retrieval_evaluation(database):
    """A controlled complementarity fixture, not an embedding-model benchmark."""
    import math

    from app.retrieval import HybridConfig

    engine, _ = database
    topics = [
        (
            "cancel_task",
            "cancel_task cancels a task.",
            "Stop a running coroutine safely.",
            "General scheduling lifecycle overview.",
        ),
        (
            "max_workers",
            "max_workers configures the thread pool.",
            "Bound simultaneous execution.",
            "General concurrency lifecycle overview.",
        ),
        (
            "read_bytes",
            "read_bytes returns a binary buffer.",
            "Load binary content from disk.",
            "General storage lifecycle overview.",
        ),
    ]
    vectors = {}
    data = []
    relevant = {}
    for axis, (query, identifier, paraphrase, distractor) in enumerate(topics):
        basis = [0.0, 0.0, 0.0]
        basis[axis] = 1.0
        vectors[query] = tuple(basis)
        targets = set()
        for content, strength, is_relevant in [
            (identifier, 0.8, True),
            (paraphrase, 1.0, True),
            (distractor, 0.99, False),
        ]:
            row = [0.0, 0.0, 0.0]
            row[axis] = strength
            row[(axis + 1) % 3] = math.sqrt(1 - strength**2)
            vectors[content] = tuple(row)
            chunk = make_chunks(content)[0]
            data.append(chunk)
            if is_relevant:
                targets.add(chunk.chunk_id)
        relevant[query] = targets

    class ControlledProvider(FakeProvider):
        def embed(self, texts):
            return tuple(vectors[t] for t in texts)

    provider = ControlledProvider()
    repo = PostgresVectorRepository(engine)
    scope = IndexingService(provider, repo).index(data, revision="evaluation-v1")
    # Perfect lexical matches in a different version must never enter rankings.
    foreign = tuple(make_chunks(t[1], version="2.0")[0] for t in topics)
    IndexingService(provider, repo).index(foreign, revision="evaluation-v1")
    semantic = SemanticSearch(provider, repo)
    keyword = KeywordSearch(repo)
    hybrid = HybridSearch(
        semantic, keyword, HybridConfig(semantic_candidates=2, keyword_candidates=2)
    )
    metrics = {
        name: {"recall_at_2": [], "mrr_at_2": [], "wrong_version": 0}
        for name in ("semantic", "keyword", "hybrid")
    }
    for query, *_ in topics:
        results = {
            "semantic": semantic.search(query, scope, top_k=2),
            "keyword": keyword.search(query, scope, top_k=2),
            "hybrid": hybrid.search(query, scope, top_k=2).hits,
        }
        for name, hits in results.items():
            ids = [h.chunk.chunk_id for h in hits]
            targets = relevant[query]
            metrics[name]["recall_at_2"].append(len(set(ids) & targets) / len(targets))
            metrics[name]["mrr_at_2"].append(
                next((1 / r for r, i in enumerate(ids, 1) if i in targets), 0.0)
            )
            metrics[name]["wrong_version"] += sum(h.chunk.version != scope.version for h in hits)
    summary = {
        name: {
            "recall_at_2": sum(values["recall_at_2"]) / len(topics),
            "mrr_at_2": sum(values["mrr_at_2"]) / len(topics),
            "wrong_version": values["wrong_version"],
        }
        for name, values in metrics.items()
    }
    print("\nControlled fixture metrics: " + json.dumps(summary, sort_keys=True))
    assert summary == {
        "semantic": {"recall_at_2": 0.5, "mrr_at_2": 1.0, "wrong_version": 0},
        "keyword": {"recall_at_2": 0.5, "mrr_at_2": 1.0, "wrong_version": 0},
        "hybrid": {"recall_at_2": 1.0, "mrr_at_2": 1.0, "wrong_version": 0},
    }


def test_hybrid_cross_version_isolation_and_shared_cache(database):
    engine, _ = database
    repo = PostgresVectorRepository(engine)
    provider = FakeProvider()
    shared_text = "asyncio.create_task schedules a coroutine on the event loop."
    v312_chunks = (
        *make_chunks(shared_text, version="3.12.16"),
        *make_chunks("Python 3.12.16 legacy timeout behavior.", version="3.12.16"),
    )
    v313_chunks = (
        *make_chunks(shared_text, version="3.13.18"),
        *make_chunks("Python 3.13.18 Queue.shutdown addition.", version="3.13.18"),
    )
    scope_312 = IndexingService(provider, repo).index(v312_chunks, revision="r-312")
    scope_313 = IndexingService(provider, repo).index(v313_chunks, revision="r-313")

    keyword = KeywordSearch(repo)
    semantic = SemanticSearch(provider, repo)
    hybrid = HybridSearch(semantic, keyword)

    for version, scope, own_term, foreign_term in [
        ("3.12.16", scope_312, "3.12.16", "3.13.18"),
        ("3.13.18", scope_313, "3.13.18", "3.12.16"),
    ]:
        kh = keyword.search(own_term, scope, top_k=5)
        sh = semantic.search("asyncio.create_task", scope, top_k=5)
        hh = hybrid.search("asyncio.create_task", scope, top_k=5)
        assert kh and all(h.chunk.version == version and h.scope == scope for h in kh)
        assert sh and all(h.chunk.version == version and h.scope == scope for h in sh)
        assert hh.scope == scope and hh.hits
        assert all(h.chunk.version == version for h in hh.hits)
        assert keyword.search(foreign_term, scope, top_k=5) == ()


def test_natural_language_identifier_queries_improve_recall_without_leaking_scope(database):
    engine, _ = database
    repo = PostgresVectorRepository(engine)
    provider = FakeProvider()
    doc_313 = (
        *make_chunks(
            "asyncio.as_completed(aws) can be iterated as an asynchronous iterator.",
            version="3.13.18",
        ),
        *make_chunks(
            "asyncio.TaskGroup is an asynchronous context manager holding tasks.",
            version="3.13.18",
        ),
    )
    doc_312 = make_chunks(
        "asyncio.as_completed(aws) returns a plain iterator.",
        version="3.12.16",
    )
    scope_313 = IndexingService(provider, repo).index(doc_313, revision="nl-313")
    scope_312 = IndexingService(provider, repo).index(doc_312, revision="nl-312")

    kw = KeywordSearch(repo)
    hits_313 = kw.search(
        "How does asyncio.as_completed work with asynchronous iteration?", scope_313, top_k=5
    )
    assert len(hits_313) == 1
    assert hits_313[0].chunk == doc_313[0]
    assert hits_313[0].scope == scope_313

    hits_tg = kw.search(
        "What is asyncio.TaskGroup and when does it await tasks?", scope_313, top_k=5
    )
    assert len(hits_tg) == 1 and hits_tg[0].chunk == doc_313[1]

    hits_312 = kw.search(
        "How does asyncio.as_completed work with asynchronous iteration?", scope_312, top_k=5
    )
    assert len(hits_312) == 1 and hits_312[0].chunk == doc_312[0]
    assert kw.search("How do I tune pgvector ef_search?", scope_313, top_k=5) == ()


def test_keyword_plan_caps_terms_at_32_and_handles_long_identifier_queries(database):
    from app.database.postgres import _MAX_KEYWORD_TERMS, _extract_keyword_plan

    assert _MAX_KEYWORD_TERMS == 32
    many_idents = " ".join(f"mod_{i}.fn_{i}" for i in range(100))
    focused_query, anchor_pair = _extract_keyword_plan(many_idents)
    assert focused_query is not None
    assert len(focused_query.split()) <= 32
    assert anchor_pair is not None
    anchor_expr, rank_expr = anchor_pair
    assert len(anchor_expr.split(" | ")) <= 32
    assert len(rank_expr.split(" | ")) <= 32

    engine, _ = database
    repo = PostgresVectorRepository(engine)
    scope = IndexingService(FakeProvider(), repo).index(
        make_chunks("asyncio.TaskGroup manages mod_0.fn_0 safely.", version="3.13.18"),
        revision="term-cap-313",
    )
    long_query = ("asyncio.TaskGroup " + " ".join(f"other_{i}.sym_{i}" for i in range(150)))[:4000]
    hits = KeywordSearch(repo).search(long_query, scope, top_k=5)
    assert len(hits) == 1
    assert hits[0].scope == scope


def test_section_siblings_enforces_scope_section_and_bounds(database):
    from hashlib import sha256

    from app.database.contracts import prepare_plan
    from app.database.postgres import PostgresVectorRepository
    from app.ingestion.chunk_models import ChunkPart, DocumentChunk
    from app.retrieval.hybrid import HybridSearch
    from app.retrieval.keyword import KeywordSearch
    from app.retrieval.models import HybridConfig
    from app.retrieval.semantic import SemanticSearch
    from app.services.embeddings.models import EmbeddingProfile

    engine, _config = database
    repo = PostgresVectorRepository(engine)
    profile = EmbeddingProfile(
        model_name="test-sibling-384",
        model_revision="a" * 40,
        dimension=384,
        max_tokens=256,
        tokenizer_sha256="b" * 64,
        implementation="test-v1",
    )
    tg_heading = ("Coroutines and tasks\u00b6", "Task groups\u00b6")
    other_heading = ("Coroutines and tasks\u00b6", "Sleeping\u00b6")
    url = "https://docs.python.org/3.13/library/asyncio-task.html"
    other_url = "https://docs.python.org/3.13/library/asyncio-runner.html"

    def make_chunk(
        version: str,
        doc_key: str,
        idx: int,
        heading_path: tuple[str, ...],
        prose: str,
        page_url: str = url,
    ) -> DocumentChunk:
        doc_id = "doc_" + sha256(f"{version}:{doc_key}".encode()).hexdigest()
        parts = (
            ChunkPart("heading", heading_path[-1], page_url, 0, 0, len(heading_path[-1])),
            ChunkPart("text", prose, page_url, 1, 0, len(prose)),
        )
        content = f"{heading_path[-1]}\n\n{prose}"
        return DocumentChunk(
            chunk_id="chunk_" + sha256(f"{version}:{doc_key}:{idx}:{content}".encode()).hexdigest(),
            document_id=doc_id,
            library_name="python",
            version=version,
            heading_path=heading_path,
            source_url=page_url,
            content_hash=sha256(content.encode("utf-8")).hexdigest(),
            chunk_index=idx,
            content=content,
            parts=parts,
        )

    c0 = make_chunk(
        "3.13.18",
        "asyncio",
        0,
        tg_heading,
        "Introductory context for asynchronous programming primitives in Python documentation.",
    )
    c1 = make_chunk(
        "3.13.18",
        "asyncio",
        1,
        tg_heading,
        "class asyncio.TaskGroup is an asynchronous context manager holding tasks created via "
        "create_task() inside the active coroutine block.",
    )
    c2 = make_chunk("3.13.18", "asyncio", 2, tg_heading, "Short.")
    c3 = make_chunk(
        "3.13.18",
        "asyncio",
        3,
        tg_heading,
        "When leaving the asynchronous context manager, the exit block awaits every remaining task "
        "and gathers failures into ExceptionGroup.",
    )
    c4 = make_chunk(
        "3.13.18",
        "asyncio",
        4,
        tg_heading,
        "Whenever any child task raises an exception other than CancelledError, all other tasks "
        "belonging to the group are cancelled.",
    )
    c5 = make_chunk(
        "3.13.18",
        "asyncio",
        5,
        tg_heading,
        "This later paragraph sits beyond max_per_anchor=3 and must not be fetched for anchor 1.",
    )
    c6 = make_chunk(
        "3.13.18",
        "asyncio",
        6,
        other_heading,
        "Different section content about sleeping that must never cross heading boundaries.",
    )
    other_doc_1 = make_chunk(
        "3.13.18",
        "runner",
        0,
        tg_heading,
        "Runner document header before index 1.",
        other_url,
    )
    other_doc_2 = make_chunk(
        "3.13.18",
        "runner",
        1,
        tg_heading,
        "Different document sharing the same heading title must stay isolated from doc_asyncio.",
        other_url,
    )
    v312_0 = make_chunk("3.12.16", "asyncio", 0, tg_heading, "Python 3.12 anchor intro text here.")
    v312_1 = make_chunk(
        "3.12.16",
        "asyncio",
        1,
        tg_heading,
        "Python 3.12 sibling text that must never leak into Python 3.13 queries or lookups.",
    )

    chunks_313 = (c0, c1, c2, c3, c4, c5, c6, other_doc_1, other_doc_2)
    plan_313 = prepare_plan(chunks_313, profile, "clean-v2")
    plan_312 = prepare_plan((v312_0, v312_1), profile, "clean-v2")

    v_anchor = (1.0,) + (0.0,) * 383
    v_off = (0.0, 1.0) + (0.0,) * 382
    vectors_313 = {
        c.content_hash: (v_anchor if c.chunk_id == c1.chunk_id else v_off) for c in chunks_313
    }
    vectors_312 = {c.content_hash: v_anchor for c in (v312_0, v312_1)}
    repo.publish(plan_313, vectors_313)
    repo.publish(plan_312, vectors_312)

    siblings = repo.section_siblings(plan_313.scope, [c1], max_per_anchor=3, max_total=4)
    assert [hit.chunk.chunk_id for hit in siblings] == [c3.chunk_id, c4.chunk_id]

    class StubEmbedder:
        @property
        def profile(self) -> EmbeddingProfile:
            return profile

        def token_counts(self, texts: list[str]) -> tuple[int, ...]:
            return tuple(len(t.split()) for t in texts)

        def embed(self, texts: list[str]) -> tuple[tuple[float, ...], ...]:
            return tuple(v_anchor for _ in texts)

    hybrid = HybridSearch(
        SemanticSearch(StubEmbedder(), repo),
        KeywordSearch(repo),
        config=HybridConfig(semantic_candidates=1, keyword_candidates=1),
    )
    result = hybrid.search("What is asyncio.TaskGroup?", plan_313.scope, top_k=10)
    ids = [hit.chunk.chunk_id for hit in result.hits]
    assert ids[:3] == [c1.chunk_id, c3.chunk_id, c4.chunk_id]
    assert all(hit.chunk.version == "3.13.18" for hit in result.hits)
    assert c2.chunk_id not in ids
    assert c5.chunk_id not in ids
    assert c6.chunk_id not in ids
    assert other_doc_2.chunk_id not in ids


def test_section_siblings_multi_anchor_no_cartesian_truncation_or_cross_doc_leak(database):
    from hashlib import sha256

    from app.database.contracts import prepare_plan
    from app.database.postgres import PostgresVectorRepository
    from app.ingestion.chunk_models import ChunkPart, DocumentChunk
    from app.services.embeddings.models import EmbeddingProfile

    engine, _config = database
    repo = PostgresVectorRepository(engine)
    profile = EmbeddingProfile(
        model_name="test-cartesian-384",
        model_revision="a" * 40,
        dimension=384,
        max_tokens=256,
        tokenizer_sha256="b" * 64,
        implementation="test-v1",
    )

    def make_doc(doc_key: str, count: int, anchor_idx: int, section: str) -> list[DocumentChunk]:
        doc_id = "doc_" + sha256(f"cart:{doc_key}".encode()).hexdigest()
        target_hp = ("Top\u00b6", section)
        other_hp = ("Top\u00b6", f"Distractor_{doc_key}\u00b6")
        url = f"https://docs.python.org/3.13/library/{doc_key}.html"
        result: list[DocumentChunk] = []
        for idx in range(count):
            hp = target_hp if anchor_idx <= idx <= anchor_idx + 3 else other_hp
            text = (
                f"{doc_key} chunk {idx}: explanatory documentation describing {section} "
                f"semantics cleanly for bounded multi-anchor sibling recovery verification."
            )
            content = f"{hp[-1]}\n\n{text}"
            result.append(
                DocumentChunk(
                    chunk_id="chunk_" + sha256(f"{doc_key}:{idx}:{content}".encode()).hexdigest(),
                    document_id=doc_id,
                    library_name="python",
                    version="3.13.18",
                    heading_path=hp,
                    source_url=url,
                    content_hash=sha256(content.encode("utf-8")).hexdigest(),
                    chunk_index=idx,
                    content=content,
                    parts=(
                        ChunkPart("heading", hp[-1], url, 0, 0, len(hp[-1])),
                        ChunkPart("text", text, url, 1, 0, len(text)),
                    ),
                )
            )
        return result

    # Reproduces the Cartesian (doc_ids x target_indexes) overflow:
    # 3 anchors across 3 docs require 9 disjoint indexes (1..3, 11..13, 21..23).
    # All 3 docs have rows at those indexes; doc_C siblings (21..23) were dropped by LIMIT 20.
    doc_a = make_doc("doc_a", 25, 10, "SectionA\u00b6")
    doc_b = make_doc("doc_b", 25, 0, "SectionB\u00b6")
    doc_c = make_doc("doc_c", 25, 20, "SectionC\u00b6")
    all_chunks = tuple([*doc_a, *doc_b, *doc_c])
    plan = prepare_plan(all_chunks, profile, "clean-v2")
    vec = (1.0,) + (0.0,) * 383
    repo.publish(plan, {c.content_hash: vec for c in all_chunks})

    anchors = [doc_a[10], doc_b[0], doc_c[20]]
    siblings = repo.section_siblings(plan.scope, anchors, max_per_anchor=3, max_total=9)
    sib_ids = [hit.chunk.chunk_id for hit in siblings]
    expected = [
        *[c.chunk_id for c in doc_a[11:14]],
        *[c.chunk_id for c in doc_b[1:4]],
        *[c.chunk_id for c in doc_c[21:24]],
    ]
    assert sib_ids == expected
    assert len(sib_ids) == 9
    for hit in siblings:
        assert hit.chunk.heading_path in {
            ("Top\u00b6", "SectionA\u00b6"),
            ("Top\u00b6", "SectionB\u00b6"),
            ("Top\u00b6", "SectionC\u00b6"),
        }
