"""Read-only discovery of published scopes; no model or indexing dependencies."""

import re
from typing import Protocol

from sqlalchemy import Engine, Select, and_, func, select
from sqlalchemy.exc import SQLAlchemyError

from app.database.contracts import CorpusRevision, CorpusScope, StorageError
from app.database.schema import cache, chunks, corpora, documents, members, profiles


class CorpusCatalog(Protocol):
    def list_ready(self) -> list[CorpusScope]: ...

    def list_revisions(self) -> list[CorpusRevision]: ...


def _is_clean_revision(revision: str) -> bool:
    return bool(re.search(r"(?:^|[-_])clean(?:$|[-_])", revision.casefold()))


def _revision_preference_key(
    revision: str, clean_parser: bool, document_count: int, chunk_count: int, corpus_id: str
) -> tuple[object, ...]:
    version_match = re.search(r"v(\d+)$", revision.casefold())
    revision_num = int(version_match.group(1)) if version_match else 0
    return (clean_parser, document_count, chunk_count, revision_num, revision, corpus_id)


def catalog_statement() -> Select[tuple[str, str, str, str]]:
    # Publication sets ready in the same transaction as the complete membership.
    # Counts additionally exclude empty corpora and any dangling/mismatched member.
    total = (
        select(func.count())
        .select_from(members)
        .where(members.c.corpus_id == corpora.c.corpus_id)
        .correlate(corpora)
        .scalar_subquery()
    )
    complete = (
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
            members.c.corpus_id == corpora.c.corpus_id,
            members.c.library_name == corpora.c.library_name,
            members.c.version == corpora.c.version,
            members.c.profile_id == corpora.c.profile_id,
            cache.c.dimension == profiles.c.dimension,
        )
        .correlate(corpora, profiles)
        .scalar_subquery()
    )
    return (
        select(corpora.c.library_name, corpora.c.version, corpora.c.corpus_id, corpora.c.profile_id)
        .select_from(corpora.join(profiles, corpora.c.profile_id == profiles.c.profile_id))
        .where(corpora.c.state == "ready", total > 0, complete == total)
        .order_by(corpora.c.library_name, corpora.c.version, corpora.c.corpus_id)
    )


def revision_statement() -> Select[tuple[str, str, str, str, str, int, int]]:
    total = (
        select(func.count())
        .select_from(members)
        .where(members.c.corpus_id == corpora.c.corpus_id)
        .correlate(corpora)
        .scalar_subquery()
    )
    complete = (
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
            members.c.corpus_id == corpora.c.corpus_id,
            members.c.library_name == corpora.c.library_name,
            members.c.version == corpora.c.version,
            members.c.profile_id == corpora.c.profile_id,
            cache.c.dimension == profiles.c.dimension,
        )
        .correlate(corpora, profiles)
        .scalar_subquery()
    )
    doc_count = (
        select(func.count(func.distinct(members.c.document_id)))
        .select_from(members)
        .where(members.c.corpus_id == corpora.c.corpus_id)
        .correlate(corpora)
        .scalar_subquery()
    )
    return (
        select(
            corpora.c.library_name,
            corpora.c.version,
            corpora.c.corpus_id,
            corpora.c.profile_id,
            corpora.c.revision,
            doc_count.label("document_count"),
            total.label("chunk_count"),
        )
        .select_from(corpora.join(profiles, corpora.c.profile_id == profiles.c.profile_id))
        .where(corpora.c.state == "ready", total > 0, complete == total)
        .order_by(corpora.c.library_name, corpora.c.version, corpora.c.corpus_id)
    )


class PostgresCorpusCatalog:
    def __init__(self, engine: Engine) -> None:
        if engine.dialect.name != "postgresql":
            raise ValueError("Corpus catalog requires PostgreSQL")
        self.engine = engine

    def list_ready(self) -> list[CorpusScope]:
        try:
            with self.engine.connect() as connection:
                return [
                    CorpusScope.model_validate(dict(row))
                    for row in connection.execute(catalog_statement()).mappings()
                ]
        except (SQLAlchemyError, ValueError) as error:
            raise StorageError("Corpus catalog read failed") from error

    def list_revisions(self) -> list[CorpusRevision]:
        try:
            with self.engine.connect() as connection:
                rows = [dict(row) for row in connection.execute(revision_statement()).mappings()]
                by_version: dict[tuple[str, str], list[dict[str, object]]] = {}
                for row in rows:
                    key = (str(row["library_name"]), str(row["version"]))
                    by_version.setdefault(key, []).append(row)
                revisions: list[CorpusRevision] = []
                for key in sorted(by_version):
                    group = by_version[key]
                    ranked = sorted(
                        group,
                        key=lambda row: _revision_preference_key(
                            str(row["revision"]),
                            _is_clean_revision(str(row["revision"])),
                            int(row["document_count"]),  # type: ignore[call-overload]
                            int(row["chunk_count"]),  # type: ignore[call-overload]
                            str(row["corpus_id"]),
                        ),
                        reverse=True,
                    )
                    for idx, row in enumerate(ranked):
                        revision = str(row["revision"])
                        scope = CorpusScope.model_validate(
                            {
                                "library_name": row["library_name"],
                                "version": row["version"],
                                "corpus_id": row["corpus_id"],
                                "profile_id": row["profile_id"],
                            }
                        )
                        revisions.append(
                            CorpusRevision(
                                scope=scope,
                                revision=revision,
                                document_count=int(row["document_count"]),  # type: ignore[call-overload]
                                chunk_count=int(row["chunk_count"]),  # type: ignore[call-overload]
                                clean_parser=_is_clean_revision(revision),
                                preferred=(idx == 0),
                            )
                        )
                return revisions
        except (SQLAlchemyError, ValueError) as error:
            raise StorageError("Corpus catalog read failed") from error
