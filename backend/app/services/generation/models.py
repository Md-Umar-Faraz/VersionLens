"""Provider-neutral generation contracts and bounded structured answers."""

import json
import re
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def local_endpoint(value: str) -> str:
    """Numeric loopback only: no DNS, credentials, proxies or arbitrary URL paths."""
    parsed = urlsplit(value)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "::1"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
        or any(c.isspace() or ord(c) < 32 or c in "\\?#" for c in value)
        or parsed.port is None
        or not 1 <= parsed.port <= 65535
    ):
        raise ValueError("Ollama URL must be an HTTP numeric-loopback origin with an explicit port")
    return value


class GenerationConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen3:4b"
    context_tokens: int = Field(default=4096, ge=2048, le=8192)
    output_tokens: int = Field(default=768, ge=128, le=2048)
    template_reserve: int = Field(default=512, ge=512, le=2048)
    timeout_seconds: int = Field(default=120, ge=1, le=300)
    response_bytes: int = Field(default=262144, ge=1024, le=1048576)

    @field_validator("base_url")
    @classmethod
    def validate_endpoint(cls, value: str) -> str:
        return local_endpoint(value)

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        if not re.fullmatch(r"[\w.-]+:[\w.-]+", value, flags=re.ASCII) or "cloud" in value.lower():
            raise ValueError("An explicit local model name and tag are required")
        return value

    @model_validator(mode="after")
    def validate_budget(self) -> "GenerationConfig":
        if self.output_tokens + self.template_reserve >= self.context_tokens:
            raise ValueError("Context must leave room for the input prompt")
        return self

    @property
    def input_budget(self) -> int:
        return self.context_tokens - self.output_tokens - self.template_reserve


class StrictRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Support(StrictRecord):
    evidence_id: str = Field(pattern=r"^E[1-9][0-9]?$", max_length=3)
    quote: str = Field(min_length=1, max_length=4000)


class Claim(StrictRecord):
    text: str = Field(min_length=1, max_length=4000)
    supports: list[Support] = Field(min_length=1, max_length=5)


class GeneratedAnswer(StrictRecord):
    status: Literal["answered", "insufficient_evidence"]
    claims: list[Claim] = Field(max_length=12)
    unanswered: list[str] = Field(max_length=10)

    @model_validator(mode="after")
    def validate_answer(self) -> "GeneratedAnswer":
        if (self.status == "answered") != bool(self.claims):
            raise ValueError("Answered results need claims; abstentions must have none")
        if self.status == "insufficient_evidence" and not self.unanswered:
            raise ValueError("Abstentions must identify what cannot be answered")
        if any(not value.strip() or len(value) > 2000 for value in self.unanswered):
            raise ValueError("Unanswered aspects must be bounded nonempty text")
        if any(
            not claim.text.strip() or any(not s.quote.strip() for s in claim.supports)
            for claim in self.claims
        ):
            raise ValueError("Claims and supporting excerpts cannot be blank")
        for value in [*self.unanswered, *(claim.text for claim in self.claims)]:
            value.encode("utf-8")
            if any(ord(c) < 32 and c not in "\n\r\t" or ord(c) == 127 for c in value):
                raise ValueError("Generated text contains binary controls")
            if re.search(r"\[E[0-9]+\]", value):
                raise ValueError("Citation labels belong in supports, not generated prose")
        return self


@dataclass(frozen=True)
class GenerationRequest:
    system: str
    user: str
    schema: dict[str, Any]

    @property
    def budget_units(self) -> int:
        # Conservative byte accounting, NOT a model tokenizer. Include schema
        # separately because Ollama may incorporate it into the formatted prompt.
        return (
            len(self.system.encode("utf-8"))
            + len(self.user.encode("utf-8"))
            + len(compact_json(self.schema).encode("utf-8"))
        )


@dataclass(frozen=True)
class GenerationResult:
    content: str
    model: str
    model_digest: str
    prompt_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class GenerationMetadata:
    model: str
    model_digest: str
    prompt_tokens: int
    output_tokens: int


def compact_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def strict_json(value: str | bytes) -> Any:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = item
        return result

    def invalid_constant(value: str) -> Any:
        raise ValueError("Nonfinite JSON number")

    return json.loads(value, object_pairs_hook=pairs, parse_constant=invalid_constant)
