"""Transactional pgvector adapter with immutable membership and exact scoped search."""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any
from urllib.parse import urldefrag

from sqlalchemy import (
    Connection,
    Engine,
    Table,
    and_,
    bindparam,
    func,
    literal_column,
    or_,
    select,
    text,
    update,
)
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


_MAX_KEYWORD_TERMS = 32

_KEYWORD_STOP_WORDS = frozenset(
    "a an the and or but of to in on at for from with by as is are was were be been being "
    "do does did have has had can could should would will may might how what when where why "
    "which who if it its this that these those there you your about into".split()
)


def _is_version_token(token: str) -> bool:
    return bool(re.fullmatch(r"\d+(?:\.\d+)+", token))


def _is_technical_identifier(token: str) -> bool:
    if _is_version_token(token):
        return False
    if "_" in token or ("." in token and any(ch.isalpha() for ch in token)):
        return True
    if any(ch.isupper() for ch in token[1:]):
        return True
    return len(token) >= 2 and token.isupper()


def _extract_keyword_plan(query: str) -> tuple[str | None, tuple[str, str] | None]:
    """Build focused AND and identifier-anchored tsquery fallback plans when strict AND misses."""
    raw_tokens = re.findall(r"[A-Za-z0-9]+(?:[_.][A-Za-z0-9]+)*", query)
    focused_terms: list[str] = []
    identifiers: list[str] = []
    context_terms: list[str] = []
    seen_focused: set[str] = set()
    seen_idents: set[str] = set()
    seen_context: set[str] = set()

    for token in raw_tokens:
        lower = token.casefold()
        if lower in _KEYWORD_STOP_WORDS:
            continue
        if "." in token and not _is_version_token(token):
            parts = [p for p in token.split(".") if p]
            part_has_ident = False
            for part in parts:
                part_lower = part.casefold()
                if part_lower not in _KEYWORD_STOP_WORDS and part_lower not in seen_focused:
                    focused_terms.append(part)
                    seen_focused.add(part_lower)
                if _is_technical_identifier(part):
                    part_has_ident = True
                    if part_lower not in seen_idents:
                        identifiers.append(part_lower)
                        seen_idents.add(part_lower)
            if not part_has_ident and len(parts) > 1:
                leaf = parts[-1].casefold()
                if leaf not in _KEYWORD_STOP_WORDS and leaf not in seen_idents:
                    identifiers.append(leaf)
                    seen_idents.add(leaf)
            if lower not in seen_idents:
                identifiers.append(lower)
                seen_idents.add(lower)
        else:
            if lower not in seen_focused:
                focused_terms.append(token)
                seen_focused.add(lower)
            if _is_technical_identifier(token) and lower not in seen_idents:
                identifiers.append(lower)
                seen_idents.add(lower)

        for sub in re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)*", lower):
            if sub not in _KEYWORD_STOP_WORDS and sub not in seen_context:
                context_terms.append(sub)
                seen_context.add(sub)
        for sub in re.findall(r"[a-z0-9]+", lower):
            if sub not in _KEYWORD_STOP_WORDS and sub not in seen_context:
                context_terms.append(sub)
                seen_context.add(sub)

    focused_terms = focused_terms[:_MAX_KEYWORD_TERMS]
    identifiers = identifiers[:_MAX_KEYWORD_TERMS]
    focused_query = " ".join(focused_terms) if focused_terms else None
    if focused_query == " ".join(raw_tokens):
        focused_query = None

    anchor_pair: tuple[str, str] | None = None
    if identifiers:
        anchor_groups: list[str] = []
        for ident in identifiers:
            subs = [s for s in re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)*", ident) if s]
            if subs:
                anchor_groups.append(subs[0] if len(subs) == 1 else "(" + " & ".join(subs) + ")")
            if len(anchor_groups) >= _MAX_KEYWORD_TERMS:
                break
        if anchor_groups:
            anchor_expr = " | ".join(anchor_groups)
            rank_terms = list(
                dict.fromkeys([*context_terms, *re.findall(r"[a-z0-9]+", " ".join(identifiers))])
            )[:_MAX_KEYWORD_TERMS]
            rank_expr = " | ".join(rank_terms) if rank_terms else anchor_expr
            anchor_pair = (anchor_expr, rank_expr)
    return focused_query, anchor_pair


def anchored_keyword_statement(
    scope: CorpusScope, anchor_expr: str, rank_expr: str, top_k: int
) -> Any:
    anchor_q = func.to_tsquery(
        literal_column("'pg_catalog.simple'::regconfig"), bindparam("anchor_q", anchor_expr)
    )
    rank_q = func.to_tsquery(
        literal_column("'pg_catalog.simple'::regconfig"), bindparam("rank_q", rank_expr)
    )
    rank = func.ts_rank_cd(chunks.c.search_vector, rank_q)
    return (
        select(chunks.c.payload, rank.label("score"))
        .select_from(
            corpora.join(members, corpora.c.corpus_id == members.c.corpus_id).join(
                chunks, chunks.c.chunk_id == members.c.chunk_id
            )
        )
        .where(_scope_filter(scope), chunks.c.search_vector.op("@@")(anchor_q))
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
                rows = list(connection.execute(keyword_statement(scope, query, top_k)).mappings())
                if not rows:
                    focused_query, anchor_pair = _extract_keyword_plan(query)
                    if focused_query is not None:
                        rows = list(
                            connection.execute(
                                keyword_statement(scope, focused_query, top_k)
                            ).mappings()
                        )
                    if len(rows) < min(top_k, 3) and anchor_pair is not None:
                        anchor_expr, rank_expr = anchor_pair
                        seen_ids = {row["payload"]["chunk_id"] for row in rows}
                        extra = (
                            connection.execute(
                                anchored_keyword_statement(scope, anchor_expr, rank_expr, top_k)
                            )
                            .mappings()
                            .all()
                        )
                        for row in extra:
                            if row["payload"]["chunk_id"] not in seen_ids:
                                rows.append(row)
                                seen_ids.add(row["payload"]["chunk_id"])
                                if len(rows) >= top_k:
                                    break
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
                verified_count = connection.execute(
                    select(func.count())
                    .select_from(
                        members.join(
                            chunks,
                            and_(
                                members.c.chunk_id == chunks.c.chunk_id,
                                members.c.document_id == chunks.c.document_id,
                                members.c.library_name == chunks.c.library_name,
                                members.c.version == chunks.c.version,
                                members.c.content_hash == chunks.c.content_hash,
                            ),
                        )
                        .join(
                            documents,
                            and_(
                                chunks.c.document_id == documents.c.document_id,
                                chunks.c.library_name == documents.c.library_name,
                                chunks.c.version == documents.c.version,
                            ),
                        )
                        .join(
                            cache,
                            and_(
                                members.c.profile_id == cache.c.profile_id,
                                members.c.content_hash == cache.c.content_hash,
                            ),
                        )
                    )
                    .where(
                        members.c.corpus_id == plan.scope.corpus_id,
                        members.c.library_name == plan.scope.library_name,
                        members.c.version == plan.scope.version,
                        members.c.profile_id == plan.scope.profile_id,
                        cache.c.dimension == plan.profile.dimension,
                    )
                ).scalar_one()
                if verified_count != len(plan.chunks):
                    raise StorageError(
                        "Publication integrity check failed; transaction rolled back"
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

    def section_siblings(
        self,
        scope: CorpusScope,
        anchors: Sequence[DocumentChunk],
        *,
        max_per_anchor: int = 3,
        max_total: int = 4,
    ) -> tuple[SearchHit, ...]:
        """Fetch bounded following chunks within the exact same corpus, document, and section."""
        if not anchors:
            return ()
        if type(max_per_anchor) is not int or not 1 <= max_per_anchor <= 5:
            raise ValueError("max_per_anchor must be from 1 to 5")
        if type(max_total) is not int or not 1 <= max_total <= 10:
            raise ValueError("max_total must be from 1 to 10")
        bounded_anchors = tuple(anchors[:3])
        for anchor in bounded_anchors:
            if (anchor.library_name, anchor.version) != (scope.library_name, scope.version):
                raise ValueError("Anchor violates requested scope")

        anchor_ids = {anchor.chunk_id for anchor in bounded_anchors}
        chunk_index_expr: Any = literal_column("(chunks.payload ->> 'chunk_index')::int")
        pair_predicates = [
            and_(
                chunks.c.document_id == anchor.document_id,
                chunk_index_expr > anchor.chunk_index,
                chunk_index_expr <= anchor.chunk_index + max_per_anchor,
            )
            for anchor in bounded_anchors
        ]
        if not pair_predicates:
            return ()

        limit = len(bounded_anchors) * max_per_anchor
        statement = (
            select(chunks.c.payload)
            .select_from(
                corpora.join(members, corpora.c.corpus_id == members.c.corpus_id).join(
                    chunks, chunks.c.chunk_id == members.c.chunk_id
                )
            )
            .where(
                _scope_filter(scope),
                or_(*pair_predicates),
            )
            .order_by(chunks.c.document_id, chunk_index_expr, chunks.c.chunk_id)
            .limit(limit)
        )
        try:
            with self.engine.connect() as connection:
                rows = list(connection.execute(statement).mappings())
        except SQLAlchemyError as error:
            raise StorageError("Sibling chunk lookup failed") from error

        candidates: list[DocumentChunk] = []
        for row in rows:
            payload = dict(row["payload"])
            payload["heading_path"] = tuple(payload["heading_path"])
            payload["parts"] = tuple(ChunkPart(**p) for p in payload["parts"])
            chunk = DocumentChunk(**payload)
            if (chunk.library_name, chunk.version) != (scope.library_name, scope.version):
                raise MetadataConflict("Stored chunk violates requested scope")
            if chunk.chunk_id not in anchor_ids:
                candidates.append(chunk)

        selected: list[SearchHit] = []
        seen_ids: set[str] = set()
        for anchor in bounded_anchors:
            for chunk in candidates:
                if chunk.chunk_id in seen_ids:
                    continue
                if (
                    chunk.document_id == anchor.document_id
                    and chunk.heading_path == anchor.heading_path
                    and anchor.chunk_index
                    < chunk.chunk_index
                    <= anchor.chunk_index + max_per_anchor
                    and sum(
                        len(p.text.strip())
                        for p in chunk.parts
                        if p.kind == "text" and not p.is_overlap
                    )
                    >= 60
                ):
                    selected.append(SearchHit(chunk, 0.0, scope))
                    seen_ids.add(chunk.chunk_id)
                    if len(selected) >= max_total:
                        return tuple(selected)
        return tuple(selected)
