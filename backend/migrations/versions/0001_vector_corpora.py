"""Initial immutable corpus and pgvector schema, frozen at revision 0001.

The vector extension is a prerequisite provisioned by scripts/init-db.sql.
This revision does not create or remove a shared PostgreSQL extension.
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
CREATE TABLE documents (
    document_id VARCHAR(68) NOT NULL,
    library_name VARCHAR(200) NOT NULL,
    version VARCHAR(100) NOT NULL,
    source_url TEXT NOT NULL,
    PRIMARY KEY (document_id),
    UNIQUE (document_id, library_name, version)
)
""")
    op.execute("""
CREATE TABLE embedding_profiles (
    profile_id VARCHAR(72) NOT NULL,
    dimension INTEGER NOT NULL,
    payload JSONB NOT NULL,
    PRIMARY KEY (profile_id),
    UNIQUE (profile_id, dimension),
    CHECK (dimension BETWEEN 1 AND 2000)
)
""")
    op.execute("""
CREATE TABLE chunks (
    chunk_id VARCHAR(70) NOT NULL,
    document_id VARCHAR(68) NOT NULL,
    library_name VARCHAR(200) NOT NULL,
    version VARCHAR(100) NOT NULL,
    content_hash VARCHAR(64) NOT NULL,
    payload JSONB NOT NULL,
    PRIMARY KEY (chunk_id),
    UNIQUE (chunk_id, document_id, library_name, version, content_hash),
    FOREIGN KEY(document_id, library_name, version)
        REFERENCES documents (document_id, library_name, version)
)
""")
    op.execute("""
CREATE TABLE corpora (
    corpus_id VARCHAR(71) NOT NULL,
    library_name VARCHAR(200) NOT NULL,
    version VARCHAR(100) NOT NULL,
    profile_id VARCHAR(72) NOT NULL,
    revision VARCHAR(200) NOT NULL,
    manifest_hash VARCHAR(64) NOT NULL,
    state VARCHAR(10) NOT NULL,
    PRIMARY KEY (corpus_id),
    UNIQUE (corpus_id, library_name, version, profile_id),
    CHECK (state IN ('pending', 'ready')),
    FOREIGN KEY(profile_id) REFERENCES embedding_profiles (profile_id)
)
""")
    op.execute("""
CREATE TABLE embedding_cache (
    profile_id VARCHAR(72) NOT NULL,
    content_hash VARCHAR(64) NOT NULL,
    dimension INTEGER NOT NULL,
    embedding VECTOR NOT NULL,
    PRIMARY KEY (profile_id, content_hash),
    FOREIGN KEY(profile_id, dimension) REFERENCES embedding_profiles (profile_id, dimension),
    CHECK (vector_dims(embedding) = dimension),
    CHECK (vector_norm(embedding) BETWEEN 0.9998 AND 1.0002)
)
""")
    op.execute("""
CREATE TABLE corpus_chunks (
    corpus_id VARCHAR(71) NOT NULL,
    chunk_id VARCHAR(70) NOT NULL,
    document_id VARCHAR(68) NOT NULL,
    library_name VARCHAR(200) NOT NULL,
    version VARCHAR(100) NOT NULL,
    profile_id VARCHAR(72) NOT NULL,
    content_hash VARCHAR(64) NOT NULL,
    PRIMARY KEY (corpus_id, chunk_id),
    FOREIGN KEY(corpus_id, library_name, version, profile_id)
        REFERENCES corpora (corpus_id, library_name, version, profile_id),
    FOREIGN KEY(chunk_id, document_id, library_name, version, content_hash)
        REFERENCES chunks (chunk_id, document_id, library_name, version, content_hash),
    FOREIGN KEY(profile_id, content_hash) REFERENCES embedding_cache (profile_id, content_hash)
)
""")


def downgrade():
    op.drop_table("corpus_chunks")
    op.drop_table("embedding_cache")
    op.drop_table("corpora")
    op.drop_table("chunks")
    op.drop_table("embedding_profiles")
    op.drop_table("documents")
