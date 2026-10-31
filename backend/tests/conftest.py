import os
import re
import uuid
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url


@pytest.fixture
def database():
    value = os.environ.get("VERSIONLENS_TEST_DATABASE_URL")
    if not value:
        pytest.skip("Set VERSIONLENS_TEST_DATABASE_URL to a dedicated PostgreSQL *_test database")
    url = make_url(value)
    if url.drivername != "postgresql+psycopg" or not (url.database or "").endswith("_test"):
        pytest.fail("Integration tests require postgresql+psycopg and a dedicated *_test database")
    schema = "versionlens_test_" + uuid.uuid4().hex
    admin = create_engine(url, hide_parameters=True, connect_args={"connect_timeout": 5})
    with admin.begin() as connection:
        assert connection.scalar(text("SELECT extversion FROM pg_extension WHERE extname='vector'"))
        connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_engine(
        url,
        hide_parameters=True,
        pool_size=4,
        max_overflow=0,
        connect_args={
            "connect_timeout": 5,
            "options": f"-c search_path={schema},public "
            "-c statement_timeout=15000 -c lock_timeout=10000",
        },
    )
    config = Config(str(Path(__file__).parents[1] / "alembic.ini"))
    try:
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
        yield engine, config
    finally:
        engine.dispose()
        # Only the random schema created by this fixture is eligible for cleanup.
        try:
            assert re.fullmatch(r"versionlens_test_[0-9a-f]{32}", schema)
            with admin.begin() as connection:
                connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        finally:
            admin.dispose()
