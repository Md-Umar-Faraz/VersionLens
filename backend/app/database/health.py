"""Read-only database, pgvector, and Alembic migration readiness checks."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, text
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import BACKEND_ROOT, Settings
from app.database.connection import create_database_engine


@dataclass(frozen=True)
class DatabaseReadiness:
    database_status: Literal["ready", "unconfigured", "unavailable"]
    pgvector_status: Literal["ready", "unavailable", "unknown"]
    pgvector_version: str | None
    migrations_status: Literal["ready", "outdated", "unknown"]
    current_revision: str | None
    expected_revision: str | None


@lru_cache(maxsize=1)
def _expected_alembic_head() -> str | None:
    config = Config(str(BACKEND_ROOT / "alembic.ini"))
    head: str | None = ScriptDirectory.from_config(config).get_current_head()
    return head


def check_database_readiness(
    settings: Settings,
    engine: Engine | None = None,
) -> DatabaseReadiness:
    """Verify PostgreSQL connectivity, pgvector, and Alembic head without leaking secrets."""
    expected_revision = _expected_alembic_head()
    if engine is None and settings.database_url is None:
        return DatabaseReadiness(
            database_status="unconfigured",
            pgvector_status="unknown",
            pgvector_version=None,
            migrations_status="unknown",
            current_revision=None,
            expected_revision=expected_revision,
        )

    owns_engine = engine is None
    active_engine = engine if engine is not None else create_database_engine(settings)
    try:
        with active_engine.connect() as connection:
            if connection.scalar(text("SELECT 1")) != 1:
                return DatabaseReadiness(
                    database_status="unavailable",
                    pgvector_status="unknown",
                    pgvector_version=None,
                    migrations_status="unknown",
                    current_revision=None,
                    expected_revision=expected_revision,
                )

            ext_version = connection.scalar(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            )
            if isinstance(ext_version, str) and ext_version.strip():
                pgvector_status: Literal["ready", "unavailable"] = "ready"
                pgvector_version: str | None = ext_version.strip()
            else:
                pgvector_status = "unavailable"
                pgvector_version = None

            current_revision = MigrationContext.configure(connection).get_current_revision()
            migrations_status: Literal["ready", "outdated"] = (
                "ready"
                if current_revision is not None
                and expected_revision is not None
                and current_revision == expected_revision
                else "outdated"
            )
            return DatabaseReadiness(
                database_status="ready",
                pgvector_status=pgvector_status,
                pgvector_version=pgvector_version,
                migrations_status=migrations_status,
                current_revision=current_revision,
                expected_revision=expected_revision,
            )
    except (SQLAlchemyError, ValueError, OSError):
        return DatabaseReadiness(
            database_status="unavailable",
            pgvector_status="unknown",
            pgvector_version=None,
            migrations_status="unknown",
            current_revision=None,
            expected_revision=expected_revision,
        )
    finally:
        if owns_engine:
            active_engine.dispose()
