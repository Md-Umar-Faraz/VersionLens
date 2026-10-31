"""Derived full-text search data; existing immutable records and IDs are unchanged."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import TSVECTOR

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade():
    # Explicit configuration makes the generated expression immutable and keeps
    # indexing independent of a connection's default_text_search_config setting.
    op.add_column(
        "chunks",
        sa.Column(
            "search_vector",
            TSVECTOR(),
            sa.Computed(
                "to_tsvector('pg_catalog.simple'::regconfig, coalesce(payload ->> 'content', ''))",
                persisted=True,
            ),
        ),
    )
    op.create_index("ix_chunks_search_vector", "chunks", ["search_vector"], postgresql_using="gin")


def downgrade():
    op.drop_index("ix_chunks_search_vector", table_name="chunks")
    op.drop_column("chunks", "search_vector")
