"""PostgreSQL schema; migrations, never API startup, create these tables."""

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    CheckConstraint,
    Column,
    Computed,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR

metadata = MetaData()

profiles = Table(
    "embedding_profiles",
    metadata,
    Column("profile_id", String(72), primary_key=True),
    Column("dimension", Integer, nullable=False),
    Column("payload", JSONB, nullable=False),
    UniqueConstraint("profile_id", "dimension"),
    CheckConstraint("dimension BETWEEN 1 AND 2000"),
)
documents = Table(
    "documents",
    metadata,
    Column("document_id", String(68), primary_key=True),
    Column("library_name", String(200), nullable=False),
    Column("version", String(100), nullable=False),
    Column("source_url", Text, nullable=False),
    UniqueConstraint("document_id", "library_name", "version"),
)
chunks = Table(
    "chunks",
    metadata,
    Column("chunk_id", String(70), primary_key=True),
    Column("document_id", String(68), nullable=False),
    Column("library_name", String(200), nullable=False),
    Column("version", String(100), nullable=False),
    Column("content_hash", String(64), nullable=False),
    Column("payload", JSONB, nullable=False),
    Column(
        "search_vector",
        TSVECTOR,
        Computed(
            "to_tsvector('pg_catalog.simple'::regconfig, coalesce(payload ->> 'content', ''))",
            persisted=True,
        ),
    ),
    UniqueConstraint("chunk_id", "document_id", "library_name", "version", "content_hash"),
    ForeignKeyConstraint(
        ["document_id", "library_name", "version"],
        ["documents.document_id", "documents.library_name", "documents.version"],
    ),
)
Index("ix_chunks_search_vector", chunks.c.search_vector, postgresql_using="gin")
cache = Table(
    "embedding_cache",
    metadata,
    Column("profile_id", String(72), primary_key=True),
    Column("content_hash", String(64), primary_key=True),
    Column("dimension", Integer, nullable=False),
    Column("embedding", VECTOR(), nullable=False),
    ForeignKeyConstraint(
        ["profile_id", "dimension"],
        ["embedding_profiles.profile_id", "embedding_profiles.dimension"],
    ),
    CheckConstraint("vector_dims(embedding) = dimension"),
    CheckConstraint("vector_norm(embedding) BETWEEN 0.9998 AND 1.0002"),
)
corpora = Table(
    "corpora",
    metadata,
    Column("corpus_id", String(71), primary_key=True),
    Column("library_name", String(200), nullable=False),
    Column("version", String(100), nullable=False),
    Column("profile_id", String(72), ForeignKey("embedding_profiles.profile_id"), nullable=False),
    Column("revision", String(200), nullable=False),
    Column("manifest_hash", String(64), nullable=False),
    Column("state", String(10), nullable=False),
    UniqueConstraint("corpus_id", "library_name", "version", "profile_id"),
    CheckConstraint("state IN ('pending', 'ready')"),
)
members = Table(
    "corpus_chunks",
    metadata,
    Column("corpus_id", String(71), primary_key=True),
    Column("chunk_id", String(70), primary_key=True),
    Column("document_id", String(68), nullable=False),
    Column("library_name", String(200), nullable=False),
    Column("version", String(100), nullable=False),
    Column("profile_id", String(72), nullable=False),
    Column("content_hash", String(64), nullable=False),
    ForeignKeyConstraint(
        ["corpus_id", "library_name", "version", "profile_id"],
        ["corpora.corpus_id", "corpora.library_name", "corpora.version", "corpora.profile_id"],
    ),
    ForeignKeyConstraint(
        ["chunk_id", "document_id", "library_name", "version", "content_hash"],
        [
            "chunks.chunk_id",
            "chunks.document_id",
            "chunks.library_name",
            "chunks.version",
            "chunks.content_hash",
        ],
    ),
    ForeignKeyConstraint(
        ["profile_id", "content_hash"],
        ["embedding_cache.profile_id", "embedding_cache.content_hash"],
    ),
)
