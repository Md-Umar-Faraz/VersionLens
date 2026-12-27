from dataclasses import replace
from unittest.mock import Mock

import pytest
from embedding_support import PROFILE, FakeProvider, MemoryRepository, make_chunks

from app.database.contracts import CorpusNotFound, MetadataConflict, StorageError, prepare_plan
from app.ingestion import ChunkingConfig, DocumentChunker, DocumentMetadata
from app.ingestion.models import Documentation
from app.ingestion.parsers import parse_html
from app.retrieval.semantic import SemanticSearch
from app.services.embeddings.errors import EmbeddingError, InputTooLong, InvalidEmbedding
from app.services.embeddings.models import EmbeddingProfile
from app.services.indexing import IndexingService


def test_empty_index_does_not_call_provider_or_repository():
    assert IndexingService(Mock(), Mock()).index([], revision="r1") is None


def test_index_is_idempotent_and_order_independent():
    provider, repo = FakeProvider(), MemoryRepository()
    chunks = (*make_chunks("async tasks"), *make_chunks("thread workers"))
    service = IndexingService(provider, repo, batch_size=1)
    scope = service.index(chunks, revision="r1")
    assert service.index(tuple(reversed(chunks)), revision="r1") == scope
    assert len(provider.calls) == 2 and repo.publishes == 1
    assert len(repo.payloads) == len(chunks)


def test_content_cache_reuses_vectors_but_keeps_version_and_corpus_membership():
    provider, repo = FakeProvider(), MemoryRepository()
    service = IndexingService(provider, repo)
    first = service.index(make_chunks(version="1.0"), revision="r1")
    second = service.index(make_chunks(version="2.0"), revision="r1")
    third = service.index(make_chunks(version="1.0"), revision="r2")
    assert len({first.corpus_id, second.corpus_id, third.corpus_id}) == 3
    assert len(provider.calls) == 1 and len(repo.vectors) == 1 and len(repo.payloads) == 2
    for scope in (first, second, third):
        hits = SemanticSearch(provider, repo).search("async", scope)
        assert hits and all(h.scope == scope and h.chunk.version == scope.version for h in hits)


def test_profiles_do_not_share_cached_vectors_even_with_same_dimension():
    repo = MemoryRepository()
    first = FakeProvider()
    other = FakeProvider(EmbeddingProfile(**(PROFILE.model_dump() | {"implementation": "v2"})))
    a = IndexingService(first, repo).index(make_chunks(), revision="r1")
    b = IndexingService(other, repo).index(make_chunks(), revision="r1")
    assert a.profile_id != b.profile_id and len(repo.vectors) == 2
    assert len(other.calls) == 1
    with pytest.raises(ValueError, match="profile"):
        SemanticSearch(other, repo).search("async", a)


def test_token_preflight_rejects_whole_corpus_before_any_embedding_or_write(monkeypatch):
    provider, repo = FakeProvider(), MemoryRepository()
    chunks = (*make_chunks("short"), *make_chunks("oversized"))
    monkeypatch.setattr(
        provider, "token_counts", lambda texts: tuple(257 if t == "oversized" else 3 for t in texts)
    )
    with pytest.raises(InputTooLong, match="1 inputs exceed"):
        IndexingService(provider, repo).index(chunks, revision="r1")
    assert not provider.calls and not repo.plans and not repo.vectors


def test_mid_batch_failure_publishes_nothing_and_retry_succeeds(monkeypatch):
    provider, repo = FakeProvider(), MemoryRepository()
    real = provider.embed
    embed = Mock(side_effect=[((1.0, 0.0, 0.0),), RuntimeError("backend failure")])
    monkeypatch.setattr(provider, "embed", embed)
    chunks = (*make_chunks("async"), *make_chunks("thread"))
    with pytest.raises(EmbeddingError, match="generation failed"):
        IndexingService(provider, repo, batch_size=1).index(chunks, revision="r1")
    assert not repo.plans and not repo.vectors
    monkeypatch.setattr(provider, "embed", real)
    assert IndexingService(provider, repo).index(chunks, revision="r1")


@pytest.mark.parametrize("values", [(), ((1.0, 0.0),), ((float("nan"), 0.0, 0.0),)])
def test_provider_invalid_shape_and_values_are_not_published(values, monkeypatch):
    provider, repo = FakeProvider(), MemoryRepository()
    monkeypatch.setattr(provider, "embed", lambda texts: values)
    with pytest.raises(InvalidEmbedding):
        IndexingService(provider, repo).index(make_chunks(), revision="r1")
    assert not repo.plans


def test_database_failure_is_propagated_without_false_success(monkeypatch):
    provider, repo = FakeProvider(), MemoryRepository()
    monkeypatch.setattr(repo, "publish", Mock(side_effect=StorageError("rollback")))
    with pytest.raises(StorageError):
        IndexingService(provider, repo).index(make_chunks(), revision="r1")
    assert not repo.plans


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: replace(c, content="changed"),
        lambda c: replace(c, content_hash="0" * 64),
        lambda c: replace(c, chunk_index=3),
        lambda c: replace(c, chunk_id="invalid"),
        lambda c: replace(c, parts=()),
        lambda c: replace(c, source_url="file:///local"),
        lambda c: replace(c, heading_path=["mutable"]),
    ],
)
def test_inconsistent_chunks_fail_before_io(mutate):
    provider, repo = FakeProvider(), MemoryRepository()
    with pytest.raises(ValueError):
        IndexingService(provider, repo).index([mutate(make_chunks()[0])], revision="r1")
    assert not provider.calls and not repo.plans


def test_duplicate_and_mixed_version_chunks_rejected():
    chunk = make_chunks()[0]
    for chunks in (
        (chunk, chunk),
        (chunk, *make_chunks(version="2.0")),
        (chunk, *make_chunks(library="other")),
    ):
        with pytest.raises(ValueError):
            prepare_plan(chunks, PROFILE, "r1")


def test_changed_metadata_under_same_chunk_id_is_a_conflict():
    provider, repo = FakeProvider(), MemoryRepository()
    chunk = make_chunks()[0]
    service = IndexingService(provider, repo)
    service.index([chunk], revision="r1")
    with pytest.raises(MetadataConflict):
        service.index([replace(chunk, heading_path=("Different",))], revision="r2")
    assert len(repo.plans) == 1


def test_search_exact_scope_ranking_tie_breaks_and_limits():
    provider, repo = FakeProvider(), MemoryRepository()
    chunks = (
        *make_chunks("async async async"),
        *make_chunks("thread thread"),
        *make_chunks("file file"),
    )
    scope = IndexingService(provider, repo).index(chunks, revision="r1")
    service = SemanticSearch(provider, repo)
    hits = service.search("async", scope, top_k=2)
    assert len(hits) == 2 and hits[0].chunk.content == "async async async"
    ties = service.search("neutral", scope, top_k=10)
    assert ties == tuple(sorted(ties, key=lambda h: (-h.score, h.chunk.chunk_id)))
    for change in (
        {"version": "2.0"},
        {"library_name": "other"},
        {"corpus_id": "corpus_" + "0" * 64},
    ):
        with pytest.raises(CorpusNotFound):
            service.search("async", type(scope)(**(scope.model_dump() | change)))


@pytest.mark.parametrize("query,top_k", [("", 5), ("  ", 5), ("q", 0), ("q", 101), ("q", True)])
def test_invalid_search_input(query, top_k):
    provider, repo = FakeProvider(), MemoryRepository()
    scope = IndexingService(provider, repo).index(make_chunks(), revision="r1")
    with pytest.raises(ValueError):
        SemanticSearch(provider, repo).search(query, scope, top_k=top_k)


def test_query_over_limit_fails_without_search(monkeypatch):
    provider, repo = FakeProvider(), MemoryRepository()
    scope = IndexingService(provider, repo).index(make_chunks(), revision="r1")
    search = Mock(side_effect=AssertionError)
    monkeypatch.setattr(repo, "search", search)
    with pytest.raises(InputTooLong):
        SemanticSearch(provider, repo).search("word " * 255, scope)
    search.assert_not_called()


def test_offline_html_to_chunks_to_index_to_search_preserves_code_and_metadata():
    from datetime import UTC, datetime

    from app.services.embeddings.models import digest

    url = "https://docs.example/1.0/async"
    source = '<main><h1 id="tasks">Tasks</h1><p>async tasks</p><pre>await run()\n</pre></main>'
    title, blocks = parse_html(source, url)
    document = Documentation(
        url, url, title, "text/html", digest(source), datetime.now(UTC), blocks
    )
    chunks = DocumentChunker(ChunkingConfig(max_chars=800, overlap_chars=80)).chunk(
        document,
        DocumentMetadata(library_name="example", version="1.0"),
    )
    provider, repo = FakeProvider(), MemoryRepository()
    scope = IndexingService(provider, repo).index(chunks, revision="fixture-1")
    hit = SemanticSearch(provider, repo).search("async tasks", scope)[0]
    assert hit.chunk == chunks[0] and hit.chunk.source_url == url + "#tasks"
    assert any(p.kind == "code" and p.text == "await run()\n" for p in hit.chunk.parts)


def test_publication_validation_checks_counts_urls_dimensions_and_records_report():
    from app.services.indexing import validate_publication

    provider, repo = FakeProvider(), MemoryRepository()
    chunks = (*make_chunks("async tasks"),)
    service = IndexingService(provider, repo)
    scope = service.index(
        chunks,
        revision="r-valid",
        expected_source_urls=["https://docs.example/guide"],
        min_documents=1,
        min_chunks=1,
    )
    assert scope is not None and service.last_report is not None
    assert service.last_report.document_count == 1
    assert service.last_report.chunk_count == 1
    assert service.last_report.embedding_dimension == PROFILE.dimension
    assert service.last_report.source_urls == ("https://docs.example/guide",)

    plan = prepare_plan(chunks, PROFILE, "r-check")
    vectors = {chunks[0].content_hash: provider.embed([chunks[0].content])[0]}
    with pytest.raises(ValueError, match="at least 2 documents"):
        validate_publication(plan, vectors, min_documents=2)
    with pytest.raises(ValueError, match="at least 2 chunks"):
        validate_publication(plan, vectors, min_chunks=2)
    with pytest.raises(ValueError, match="missing expected source URLs"):
        validate_publication(plan, vectors, expected_source_urls=["https://docs.example/missing"])
    with pytest.raises(EmbeddingError, match="incomplete"):
        validate_publication(plan, {})
