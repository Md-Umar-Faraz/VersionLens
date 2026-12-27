"""Explicit engine construction with bounded connections and redacted SQL parameters."""

from typing import Any

from sqlalchemy import Connection, Engine, create_engine, event, text

from app.core.config import Settings


def _validate_timeout_ms(value: int) -> int:
    if type(value) is not int or not 100 <= value <= 120_000:
        raise ValueError("database_statement_timeout_ms must be an integer between 100 and 120000")
    return value


def _build_engine(database_url: str, settings: Settings) -> Engine:
    timeout_ms = _validate_timeout_ms(settings.database_statement_timeout_ms)
    connect_args: dict[str, Any] = {
        "connect_timeout": settings.database_connect_timeout,
    }
    if settings.database_pgbouncer:
        # PgBouncer transaction pooling rejects startup `options` and breaks
        # psycopg3 named prepared statements across pooled backend sessions.
        connect_args["prepare_threshold"] = None
    else:
        connect_args["options"] = f"-c statement_timeout={timeout_ms} -c lock_timeout={timeout_ms}"

    engine = create_engine(
        database_url,
        echo=False,
        hide_parameters=True,
        pool_size=settings.database_pool_size,
        max_overflow=settings.database_max_overflow,
        pool_timeout=settings.database_connect_timeout,
        pool_pre_ping=True,
        connect_args=connect_args,
    )
    if settings.database_pgbouncer:
        # SET LOCAL scopes timeouts to the current transaction on both
        # autobegin (engine.connect()) and explicit (engine.begin()) blocks.
        @event.listens_for(engine, "begin")
        def _apply_local_timeouts(connection: Connection) -> None:
            connection.execute(text(f"SET LOCAL statement_timeout = {timeout_ms}"))
            connection.execute(text(f"SET LOCAL lock_timeout = {timeout_ms}"))

    return engine


def create_database_engine(settings: Settings) -> Engine:
    if settings.database_url is None:
        raise ValueError("VERSIONLENS_DATABASE_URL is required for database operations")
    return _build_engine(settings.database_url.get_secret_value(), settings)


def create_admin_database_engine(settings: Settings) -> Engine:
    if settings.admin_database_url is None:
        raise ValueError(
            "VERSIONLENS_ADMIN_DATABASE_URL is required for administrative database operations"
        )
    return _build_engine(settings.admin_database_url.get_secret_value(), settings)
