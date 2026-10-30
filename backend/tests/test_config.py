import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_environment_overrides(monkeypatch):
    monkeypatch.setenv("VERSIONLENS_ENVIRONMENT", "test")
    monkeypatch.setenv("VERSIONLENS_CORS_ORIGINS", '["https://docs.example"]')
    settings = Settings(_env_file=None)
    assert settings.environment == "test"
    assert settings.cors_origins == ["https://docs.example"]


def test_unknown_environment_is_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, environment="prodution")


@pytest.mark.parametrize(
    "origin",
    [
        "*",
        "ftp://example.com",
        "http://localhost:5173/path",
        "https://user:pass@example.com",
        "http://localhost:99999",
        " https://example.com",
        "https://exam\nple.com",
        "https://example.com\t",
        "https://example.com\x00",
        "https://example.com?",
        "https://example.com#",
        "https://example.com\\other",
    ],
)
def test_invalid_cors_origins_fail_fast(origin):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, cors_origins=[origin])


def test_valid_cors_origins_are_preserved():
    origins = ["http://localhost:5173", "https://docs.example", "http://[::1]:5173"]
    assert Settings(_env_file=None, cors_origins=origins).cors_origins == origins
