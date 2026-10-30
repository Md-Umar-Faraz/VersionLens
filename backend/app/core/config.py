"""Validated, environment-based configuration; no machine-specific settings."""

from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VERSIONLENS_",
        env_file=BACKEND_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="forbid",
    )

    environment: Literal["local", "test", "production"] = "local"
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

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
