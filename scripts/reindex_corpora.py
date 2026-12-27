"""Additive, validated re-indexing of Python 3.12.16 and 3.13.18 corpora."""

import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path

from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import Settings  # noqa: E402
from app.database.catalog import PostgresCorpusCatalog  # noqa: E402
from app.database.connection import create_admin_database_engine  # noqa: E402
from app.database.postgres import PostgresVectorRepository  # noqa: E402
from app.ingestion import (  # noqa: E402
    ChunkingConfig,
    DocumentationFetcher,
    DocumentChunker,
    DocumentMetadata,
    FetchPolicy,
)
from app.services.embeddings.local import SentenceTransformerProvider  # noqa: E402
from app.services.indexing import IndexingService  # noqa: E402

RELEASES: tuple[tuple[str, str, str, str], ...] = (
    (
        "3.12.16",
        "https://docs.python.org/3.12/library/asyncio.html",
        "https://docs.python.org/3.12/library/asyncio-task.html",
        "python-3.12.16-asyncio-overview800-80-task700-70-clean-v2",
    ),
    (
        "3.13.18",
        "https://docs.python.org/3.13/library/asyncio.html",
        "https://docs.python.org/3.13/library/asyncio-task.html",
        "python-3.13.18-asyncio-overview800-80-task700-70-clean-v2",
    ),
)


def _snapshot(engine) -> dict[str, object]:
    with engine.connect() as conn:
        corpora_rows = [
            {k: str(v) for k, v in row.items()}
            for row in conn.execute(
                text(
                    "SELECT corpus_id, library_name, version, revision, state "
                    "FROM corpora ORDER BY version, corpus_id"
                )
            )
            .mappings()
            .all()
        ]
        counts = dict(
            conn.execute(
                text(
                    "SELECT "
                    "(SELECT count(*) FROM corpora) AS corpora, "
                    "(SELECT count(*) FROM documents) AS documents, "
                    "(SELECT count(*) FROM chunks) AS chunks, "
                    "(SELECT count(*) FROM embedding_cache) AS embeddings, "
                    "(SELECT count(*) FROM corpus_chunks) AS corpus_chunks"
                )
            )
            .mappings()
            .one()
        )
        per_corpus = [
            dict(row)
            for row in conn.execute(
                text(
                    "SELECT cc.corpus_id, cc.version, count(*) AS chunks, "
                    "count(DISTINCT cc.document_id) AS documents, "
                    "count(ec.embedding) AS embeddings, "
                    "min(ep.dimension) AS min_dim, max(ep.dimension) AS max_dim "
                    "FROM corpus_chunks cc "
                    "JOIN embedding_cache ec ON ec.profile_id = cc.profile_id "
                    "AND ec.content_hash = cc.content_hash "
                    "JOIN embedding_profiles ep ON ep.profile_id = cc.profile_id "
                    "GROUP BY cc.corpus_id, cc.version "
                    "ORDER BY cc.version, cc.corpus_id"
                )
            )
            .mappings()
            .all()
        ]
    return {"corpora": corpora_rows, "counts": counts, "per_corpus": per_corpus}


async def main() -> int:
    settings = Settings()
    engine = create_admin_database_engine(settings)
    try:
        before = _snapshot(engine)
        before_ids = {row["corpus_id"] for row in before["corpora"]}  # type: ignore[index]
        embeddings = SentenceTransformerProvider(
            settings.embedding_cache_dir, settings.embedding_batch_size
        )
        repo = PostgresVectorRepository(engine)
        service = IndexingService(embeddings, repo)
        fetcher = DocumentationFetcher(FetchPolicy(allowed_hosts=frozenset({"docs.python.org"})))

        reports = []
        for version, overview_url, task_url, revision in RELEASES:
            doc_overview = await fetcher.fetch(overview_url)
            doc_task = await fetcher.fetch(task_url)
            metadata = DocumentMetadata(library_name="python", version=version)
            chunks_overview = DocumentChunker(
                ChunkingConfig(max_chars=800, overlap_chars=80)
            ).chunk(doc_overview, metadata)
            chunks_task = DocumentChunker(ChunkingConfig(max_chars=700, overlap_chars=70)).chunk(
                doc_task, metadata
            )
            scope = service.index(
                (*chunks_overview, *chunks_task),
                revision=revision,
                expected_source_urls=[overview_url, task_url],
                min_documents=2,
                min_chunks=50,
            )
            assert scope is not None
            reports.append(
                {
                    "scope": scope.model_dump(),
                    "report": asdict(service.last_report) if service.last_report else None,
                    "overview_chunks": len(chunks_overview),
                    "task_chunks": len(chunks_task),
                }
            )

        after = _snapshot(engine)
        ready_ids = {s.corpus_id for s in PostgresCorpusCatalog(engine).list_ready()}
        assert before_ids <= ready_ids, "Existing ready corpora must remain ready!"
        print(
            json.dumps(
                {
                    "before_counts": before["counts"],
                    "after_counts": after["counts"],
                    "published": reports,
                    "per_corpus": after["per_corpus"],
                    "corpora": after["corpora"],
                    "legacy_preserved": before_ids <= ready_ids,
                },
                indent=2,
            )
        )
        return 0
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
