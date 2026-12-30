"""Validated, environment-based configuration; no machine-specific settings."""

from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url

from app.services.generation.models import (
    DEFAULT_OPENROUTER_BASE_URL,
    DEFAULT_OPENROUTER_MODEL,
    GenerationConfig,
)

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
    admin_database_url: SecretStr | None = Field(default=None, repr=False)
    database_pool_size: int = Field(default=5, ge=1, le=20)
    database_max_overflow: int = Field(default=5, ge=0, le=20)
    database_connect_timeout: int = Field(default=5, ge=1, le=30)
    database_statement_timeout_ms: int = Field(default=30_000, ge=100, le=120_000)
    database_pgbouncer: bool = False
    api_key: SecretStr | None = Field(default=None, repr=False)
    trust_proxy_headers: bool = False
    answer_rate_limit_enabled: bool = True
    answer_rate_limit_per_minute: int = Field(default=5, ge=1, le=1000)
    answer_rate_limit_per_day: int = Field(default=20, ge=1, le=100_000)
    answer_global_daily_cap: int = Field(default=35, ge=1, le=100_000)
    embedding_cache_dir: Path = BACKEND_ROOT.parent / "models" / "huggingface"
    embedding_batch_size: int = Field(default=16, ge=1, le=64)
    openrouter_api_key: SecretStr | None = Field(
        default=None, repr=False, validation_alias="OPENROUTER_API_KEY"
    )
    generation: GenerationConfig = Field(
        default_factory=lambda: GenerationConfig(
            keep_alive=120, validation_retries=1, premise_guard=True
        )
    )
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    @field_validator("openrouter_api_key", "api_key", mode="before")
    @classmethod
    def normalize_secret_key(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        if isinstance(value, SecretStr) and not value.get_secret_value().strip():
            return None
        return value

    @field_validator("generation", mode="before")
    @classmethod
    def parse_generation_environment(cls, value: Any) -> Any:
        # Environment variables are text. Convert only bounded decimal values
        # at this boundary; provider contracts still reject bools/floats/coercion.
        if isinstance(value, dict):
            value = dict(value)
            provider = value.get("provider", "ollama")
            if isinstance(provider, str):
                provider = provider.strip().lower()
                value["provider"] = provider
            if provider == "openrouter":
                value.setdefault("base_url", DEFAULT_OPENROUTER_BASE_URL)
                value.setdefault("model", DEFAULT_OPENROUTER_MODEL)
                value.setdefault("validation_retries", 0)
                value.setdefault("timeout_seconds", 50)
                # context_tokens bounds byte-based GenerationRequest.budget_units (6912 B).
                value.setdefault("context_tokens", 8192)
            else:
                value.setdefault("validation_retries", 1)
            value.setdefault("keep_alive", 120)
            value.setdefault("premise_guard", True)
            for name in (
                "context_tokens",
                "output_tokens",
                "template_reserve",
                "timeout_seconds",
                "response_bytes",
                "keep_alive",
                "validation_retries",
            ):
                item = value.get(name)
                if (
                    isinstance(item, str)
                    and 1 <= len(item) <= 7
                    and item.isascii()
                    and item.isdecimal()
                ):
                    value[name] = int(item)
            guard = value.get("premise_guard")
            if isinstance(guard, str) and guard.lower() in {"true", "false"}:
                value["premise_guard"] = guard.lower() == "true"
            effort = value.get("reasoning_effort")
            if isinstance(effort, str):
                cleaned_effort = effort.strip().lower()
                value["reasoning_effort"] = cleaned_effort if cleaned_effort else None
        return value

    @field_validator("database_url", "admin_database_url")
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

    @model_validator(mode="after")
    def enforce_production_generation_bounds(self) -> "Settings":
        if self.environment == "production":
            updates: dict[str, int] = {}
            if self.generation.validation_retries != 0:
                updates["validation_retries"] = 0
            if self.generation.provider == "openrouter" and self.generation.timeout_seconds > 50:
                updates["timeout_seconds"] = 50
            if updates:
                self.generation = self.generation.model_copy(update=updates)
        return self
