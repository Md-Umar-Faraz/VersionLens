"""Validated, environment-based configuration; no machine-specific settings."""

from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url

from app.services.generation.models import GenerationConfig

BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VERSIONLENS_",
        env_file=BACKEND_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="forbid",
        hide_input_in_errors=True,
        env_nested_delimiter="__",
    )

    environment: Literal["local", "test", "production"] = "local"
    database_url: SecretStr | None = Field(default=None, repr=False)
    database_connect_timeout: int = Field(default=5, ge=1, le=30)
    database_statement_timeout_ms: int = Field(default=30_000, ge=100, le=120_000)
    embedding_cache_dir: Path = BACKEND_ROOT.parent / "models" / "huggingface"
    embedding_batch_size: int = Field(default=16, ge=1, le=64)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    @field_validator("generation", mode="before")
    @classmethod
    def parse_generation_environment(cls, value: Any) -> Any:
        # Environment variables are text. Convert only bounded decimal values
        # at this boundary; provider contracts still reject bools/floats/coercion.
        if isinstance(value, dict):
            value = dict(value)
            for name in (
                "context_tokens",
                "output_tokens",
                "template_reserve",
                "timeout_seconds",
                "response_bytes",
            ):
                item = value.get(name)
                if (
                    isinstance(item, str)
                    and 1 <= len(item) <= 7
                    and item.isascii()
                    and item.isdecimal()
                ):
                    value[name] = int(item)
        return value

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        try:
            url = make_url(value.get_secret_value())
            if url.drivername != "postgresql+psycopg" or not url.host or not url.database:
                raise ValueError
            _ = url.port
        except Exception:
            raise ValueError(
                "Database URL must specify PostgreSQL with Psycopg and a database"
            ) from None
        return value

    @field_validator("cors_origins")
    @classmethod
    def validate_origins(cls, origins: list[str]) -> list[str]:
        for origin in origins:
            # urlsplit strips some whitespace/control characters, so reject these
            # before parsing instead of accepting an origin browsers will never send.
            if any(
                character.isspace() or ord(character) < 32 or ord(character) == 127
                for character in origin
            ) or any(character in origin for character in "?#\\"):
                raise ValueError(
                    "CORS origins must not contain whitespace, controls, or URL suffixes"
                )
            parsed = urlsplit(origin)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError(
                    "CORS origins must be HTTP(S) origins without paths or credentials"
                )
            # Accessing port also rejects invalid or out-of-range port numbers.
            _ = parsed.port
        return origins
