"""Read-only discovery of published scopes; no model or indexing dependencies."""

from typing import Protocol

from sqlalchemy import Engine, Select, and_, func, select
from sqlalchemy.exc import SQLAlchemyError

from app.database.contracts import CorpusScope, StorageError
from app.database.schema import cache, chunks, corpora, documents, members, profiles


class CorpusCatalog(Protocol):
    def list_ready(self) -> list[CorpusScope]: ...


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
