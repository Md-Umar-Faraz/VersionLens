"""Transactional pgvector adapter with immutable membership and exact scoped search."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any
from urllib.parse import urldefrag

from sqlalchemy import Connection, Engine, Table, and_, func, literal_column, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError

from app.database.contracts import (
    CorpusNotFound,
    CorpusScope,
    IndexPlan,
    MetadataConflict,
    SearchHit,
    StorageError,
    prepare_plan,
)
from app.database.schema import cache, chunks, corpora, documents, members, profiles
from app.ingestion.chunk_models import ChunkPart, DocumentChunk
from app.retrieval.models import validate_request
from app.services.embeddings.models import EmbeddingProfile, Vector, validate_vectors


def _json(value: object) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False))


def _immutable_insert(connection: Connection, table: Table, values: dict[str, Any]) -> None:
    connection.execute(insert(table).values(**values).on_conflict_do_nothing())
    key = and_(*(column == values[column.name] for column in table.primary_key.columns))
    row = connection.execute(select(table).where(key)).mappings().one()
    if any(row[name] != value for name, value in values.items()):
        raise MetadataConflict("An immutable record identity conflicts with existing data")


def _scope_filter(scope: CorpusScope) -> Any:
    return and_(
        corpora.c.corpus_id == scope.corpus_id,
        corpora.c.library_name == scope.library_name,
        corpora.c.version == scope.version,
        corpora.c.profile_id == scope.profile_id,
        corpora.c.state == "ready",
    )


def search_statement(scope: CorpusScope, vector: Vector, top_k: int) -> Any:
    # A materialized scope is evaluated before vector arithmetic. This also avoids
    # evaluating a different profile's dimension in a mixed-dimension cache table.
    scoped = (
        select(chunks.c.payload, chunks.c.chunk_id, cache.c.embedding)
        .select_from(
            corpora.join(members, corpora.c.corpus_id == members.c.corpus_id)
            .join(chunks, chunks.c.chunk_id == members.c.chunk_id)
            .join(
                cache,
                and_(
                    cache.c.profile_id == members.c.profile_id,
                    cache.c.content_hash == members.c.content_hash,
                ),
            )
        )
        .where(_scope_filter(scope))
        .cte("scoped_chunks")
        .prefix_with("MATERIALIZED")
    )
    distance = scoped.c.embedding.cosine_distance(list(vector))
    return (
        select(scoped.c.payload, (1 - distance).label("score"))
        .order_by(distance, scoped.c.chunk_id)
        .limit(top_k)
    )


def keyword_statement(scope: CorpusScope, query: str, top_k: int) -> Any:
    tsquery = func.plainto_tsquery(literal_column("'pg_catalog.simple'::regconfig"), query)
    rank = func.ts_rank_cd(chunks.c.search_vector, tsquery)
    # Both the scope predicate and @@ apply in SQL before ORDER BY/LIMIT. Do
    # not materialize all chunks first: PostgreSQL may use the GIN index here.
    return (
        select(chunks.c.payload, rank.label("score"))
        .select_from(
            corpora.join(members, corpora.c.corpus_id == members.c.corpus_id).join(
                chunks, chunks.c.chunk_id == members.c.chunk_id
            )
        )
        .where(_scope_filter(scope), chunks.c.search_vector.op("@@")(tsquery))
        .order_by(rank.desc(), chunks.c.chunk_id)
        .limit(top_k)
    )


class PostgresVectorRepository:
    def __init__(self, engine: Engine):
        if engine.dialect.name != "postgresql":
            raise ValueError("This repository requires PostgreSQL with pgvector")
        self.engine = engine

    def keyword_search(self, scope: CorpusScope, query: str, top_k: int) -> tuple[SearchHit, ...]:
        validate_request(query, top_k)
        try:
            with self.engine.connect() as connection:
                if (
                    connection.execute(
                        select(corpora.c.corpus_id).where(_scope_filter(scope))
                    ).first()
                    is None
                ):
                    raise CorpusNotFound("No ready corpus exists for the exact requested scope")
                rows = connection.execute(keyword_statement(scope, query, top_k)).mappings()
                hits = []
                for row in rows:
                    payload = dict(row["payload"])
                    payload["heading_path"] = tuple(payload["heading_path"])
                    payload["parts"] = tuple(ChunkPart(**p) for p in payload["parts"])
                    chunk = DocumentChunk(**payload)
                    if (chunk.library_name, chunk.version) != (scope.library_name, scope.version):
                        raise MetadataConflict("Stored chunk violates requested scope")
                    hits.append(SearchHit(chunk, float(row["score"]), scope))
                return tuple(hits)
        except SQLAlchemyError as error:
            raise StorageError("Keyword search failed") from error

    def contains(self, plan: IndexPlan) -> bool:
        try:
            with self.engine.connect() as connection:
                row = (
                    connection.execute(select(corpora).where(_scope_filter(plan.scope)))
                    .mappings()
                    .one_or_none()
                )
                if row is None:
                    return False
                if row["manifest_hash"] != plan.manifest_hash or row["revision"] != plan.revision:
                    raise MetadataConflict("Corpus identity conflicts with its manifest")
                return True
        except SQLAlchemyError as error:
            raise StorageError("Unable to check corpus publication") from error

    def cached(self, profile: EmbeddingProfile, hashes: Sequence[str]) -> dict[str, Vector]:
        if not hashes:
            return {}
        try:
            with self.engine.connect() as connection:
                rows = connection.execute(
                    select(cache.c.content_hash, cache.c.embedding).where(
                        cache.c.profile_id == profile.profile_id,
                        cache.c.content_hash.in_(hashes),
                    )
                )
                return {
                    row.content_hash: validate_vectors([row.embedding.tolist()], 1, profile)[0]
                    for row in rows
                }
        except SQLAlchemyError as error:
            raise StorageError("Unable to read cached embeddings") from error

    def publish(self, plan: IndexPlan, vectors: Mapping[str, Vector]) -> None:
        verified = prepare_plan(plan.chunks, plan.profile, plan.revision)
        if verified != plan or set(vectors) != {c.content_hash for c in plan.chunks}:
            raise ValueError("Publication must contain the exact validated manifest and embeddings")
        for vector in vectors.values():
            validate_vectors([vector], 1, plan.profile)
        try:
            with self.engine.begin() as connection:
                # Serialize publishers for the same immutable corpus. Other corpus
                # transactions still use uniqueness constraints for shared records.
                lock_key = int(plan.scope.corpus_id[-16:], 16)
                if lock_key >= 2**63:
                    lock_key -= 2**64
                connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": lock_key})
                existing = (
                    connection.execute(
                        select(corpora).where(corpora.c.corpus_id == plan.scope.corpus_id)
                    )
                    .mappings()
                    .one_or_none()
                )
                corpus_values = dict(
                    plan.scope.model_dump(),
                    revision=plan.revision,
                    manifest_hash=plan.manifest_hash,
                    state="ready",
                )
                if existing is not None:
                    if dict(existing) != corpus_values:
                        raise MetadataConflict("Existing corpus does not match this publication")
                    return
                _immutable_insert(
                    connection,
                    profiles,
                    {
                        "profile_id": plan.profile.profile_id,
                        "dimension": plan.profile.dimension,
                        "payload": plan.profile.model_dump(),
                    },
                )
                # Stable order for shared immutable records prevents lock-order inversions.
                by_document = {c.document_id: c for c in plan.chunks}
                for document_id in sorted(by_document):
                    chunk = by_document[document_id]
                    _immutable_insert(
                        connection,
                        documents,
                        {
                            "document_id": document_id,
                            "library_name": chunk.library_name,
                            "version": chunk.version,
                            "source_url": urldefrag(chunk.source_url)[0],
                        },
                    )
                for chunk in plan.chunks:
                    _immutable_insert(
                        connection,
                        chunks,
                        {
                            "chunk_id": chunk.chunk_id,
                            "document_id": chunk.document_id,
                            "library_name": chunk.library_name,
                            "version": chunk.version,
                            "content_hash": chunk.content_hash,
                            "payload": _json(asdict(chunk)),
                        },
                    )
                for content_hash in sorted(vectors):
                    # Concurrent identical text/profile embeddings share the first
                    # committed vector; numerical nondeterminism never overwrites it.
                    connection.execute(
                        insert(cache)
                        .values(
                            profile_id=plan.profile.profile_id,
                            content_hash=content_hash,
                            dimension=plan.profile.dimension,
                            embedding=list(vectors[content_hash]),
                        )
                        .on_conflict_do_nothing()
                    )
                connection.execute(insert(corpora).values(**(corpus_values | {"state": "pending"})))
                for chunk in plan.chunks:
                    connection.execute(
                        insert(members).values(
                            **plan.scope.model_dump(),
                            chunk_id=chunk.chunk_id,
                            document_id=chunk.document_id,
                            content_hash=chunk.content_hash,
                        )
                    )
                connection.execute(
                    update(corpora)
                    .where(corpora.c.corpus_id == plan.scope.corpus_id)
                    .values(state="ready")
                )
        except SQLAlchemyError as error:
            raise StorageError("Corpus publication failed; transaction rolled back") from error

    def search(
        self, scope: CorpusScope, profile: EmbeddingProfile, vector: Vector, top_k: int
    ) -> tuple[SearchHit, ...]:
        if scope.profile_id != profile.profile_id:
            raise ValueError("Search profile does not match scope")
        if type(top_k) is not int or not 1 <= top_k <= 100:
            raise ValueError("top_k must be from 1 to 100")
        validate_vectors([vector], 1, profile)
        try:
            with self.engine.connect() as connection:
                if (
                    connection.execute(
                        select(corpora.c.corpus_id).where(_scope_filter(scope))
                    ).first()
                    is None
                ):
                    raise CorpusNotFound("No ready corpus exists for the exact requested scope")
                rows = connection.execute(search_statement(scope, vector, top_k)).mappings()
                hits = []
                for row in rows:
                    payload = dict(row["payload"])
                    payload["heading_path"] = tuple(payload["heading_path"])
                    payload["parts"] = tuple(ChunkPart(**p) for p in payload["parts"])
                    chunk = DocumentChunk(**payload)
                    if (chunk.library_name, chunk.version) != (scope.library_name, scope.version):
                        raise MetadataConflict("Stored chunk violates requested scope")
                    hits.append(SearchHit(chunk, float(row["score"]), scope))
                return tuple(hits)
        except SQLAlchemyError as error:
            raise StorageError("Semantic search failed") from error
