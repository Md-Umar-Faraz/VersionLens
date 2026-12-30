"""Provider-neutral generation contracts and bounded structured answers."""

import json
import re
from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen3:4b"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
OPENROUTER_FREE_ROUTER_MODEL = "openrouter/free"
OPENROUTER_MODEL_PATTERN = re.compile(
    r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+(?::[A-Za-z0-9._-]+)?",
    flags=re.ASCII,
)


def is_valid_openrouter_model(value: object) -> bool:
    return (
        isinstance(value, str)
        and 1 <= len(value) <= 200
        and OPENROUTER_MODEL_PATTERN.fullmatch(value) is not None
    )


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


def openrouter_endpoint(value: str) -> str:
    """Allowlisted HTTPS OpenRouter API v1 base URL without credentials or suffixes."""
    cleaned = value.rstrip("/")
    parsed = urlsplit(cleaned)
    if (
        parsed.scheme != "https"
        or parsed.hostname != "openrouter.ai"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path != "/api/v1"
        or parsed.query
        or parsed.fragment
        or any(c.isspace() or ord(c) < 32 or c in "\\?#" for c in value)
        or (parsed.port is not None and parsed.port != 443)
    ):
        raise ValueError("OpenRouter URL must be https://openrouter.ai/api/v1")
    return cleaned


class GenerationConfig(BaseModel):
    """Generation budgets and provider settings.

    Note: ``context_tokens``, ``output_tokens``, ``template_reserve``, and
    ``input_budget`` govern conservative UTF-8 *byte* budgets in
    ``GenerationRequest.budget_units`` (prompt bytes + compact JSON schema bytes),
    not remote LLM tokenizer counts. Local Ollama keeps ``4096`` (2816 B input
    budget); OpenRouter defaults to ``8192`` (6912 B input budget) while keeping
    ``output_tokens`` capped at ``768``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    provider: Literal["ollama", "openrouter"] = "ollama"
    base_url: str = DEFAULT_OLLAMA_BASE_URL
    model: str = DEFAULT_OLLAMA_MODEL
    context_tokens: int = Field(default=4096, ge=2048, le=8192)
    output_tokens: int = Field(default=768, ge=128, le=2048)
    template_reserve: int = Field(default=512, ge=512, le=2048)
    timeout_seconds: int = Field(default=50, ge=1, le=300)
    response_bytes: int = Field(default=262144, ge=1024, le=1048576)
    keep_alive: int = Field(default=0, ge=0, le=600)
    validation_retries: int = Field(default=0, ge=0, le=2)
    premise_guard: bool = False
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] | None = None

    @model_validator(mode="after")
    def validate_provider_and_budget(self) -> "GenerationConfig":
        if self.provider == "ollama":
            local_endpoint(self.base_url)
            if (
                not re.fullmatch(r"[\w.-]+:[\w.-]+", self.model, flags=re.ASCII)
                or "cloud" in self.model.lower()
            ):
                raise ValueError("An explicit local model name and tag are required")
            if self.reasoning_effort is not None:
                raise ValueError("reasoning_effort is only supported for OpenRouter")
        else:
            normalized_url = openrouter_endpoint(self.base_url)
            if normalized_url != self.base_url:
                object.__setattr__(self, "base_url", normalized_url)
            if not is_valid_openrouter_model(self.model):
                raise ValueError("An explicit OpenRouter provider/model identifier is required")
            if "context_tokens" not in self.model_fields_set:
                object.__setattr__(self, "context_tokens", 8192)
        if self.output_tokens + self.template_reserve >= self.context_tokens:
            raise ValueError("Context must leave room for the input prompt")
        return self

    @property
    def input_budget(self) -> int:
        # Byte-based upper bound passed to select_evidence / GenerationRequest.budget_units.
        return self.context_tokens - self.output_tokens - self.template_reserve


class StrictRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


EvidenceId = Annotated[str, Field(pattern=r"^E[1-9][0-9]?$", max_length=3)]


class Support(StrictRecord):
    evidence_id: EvidenceId
    quote: str = Field(min_length=1, max_length=4000)


class Claim(StrictRecord):
    text: str = Field(min_length=1, max_length=4000)
    supports: list[Support] = Field(min_length=1, max_length=5)


class GeneratedClaim(StrictRecord):
    quote: str = Field(min_length=1, max_length=4000)
    evidence_ids: list[EvidenceId] = Field(min_length=1, max_length=5)


class GeneratedAnswer(StrictRecord):
    status: Literal["answered", "insufficient_evidence"]
    claims: list[GeneratedClaim] = Field(max_length=12)
    unanswered: list[str] = Field(max_length=10)

    @model_validator(mode="after")
    def validate_answer(self) -> "GeneratedAnswer":
        if (self.status == "answered") != bool(self.claims):
            raise ValueError("Answered results need claims; abstentions must have none")
        if self.status == "insufficient_evidence" and not self.unanswered:
            raise ValueError("Abstentions must identify what cannot be answered")
        if any(not value.strip() or len(value) > 2000 for value in self.unanswered):
            raise ValueError("Unanswered aspects must be bounded nonempty text")
        if any(not claim.quote.strip() for claim in self.claims):
            raise ValueError("Claims and supporting excerpts cannot be blank")
        for value in [*self.unanswered, *(claim.quote for claim in self.claims)]:
            value.encode("utf-8")
            if any(ord(c) < 32 and c not in "\n\r\t" or ord(c) == 127 for c in value):
                raise ValueError("Generated text contains binary controls")
            if re.search(r"\[E[0-9]+\]", value):
                raise ValueError("Citation labels belong in supports, not generated prose")
        return self


def generated_answer_schema() -> dict[str, Any]:
    """Compact model-facing contract; runtime validation remains authoritative.

    Ollama's converter supports complete anyOf branches, not if/then/else.
    Titles are annotations only. Inline single-use definitions to keep the
    conservative prompt budget no larger than the original Pydantic schema.
    """

    def without_titles(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: without_titles(item) for key, item in value.items() if key != "title"}
        if isinstance(value, list):
            return [without_titles(item) for item in value]
        return value

    base = without_titles(GeneratedAnswer.model_json_schema())
    definitions = base.pop("$defs")
    claim = definitions["GeneratedClaim"]
    answered = deepcopy(base)
    abstention = deepcopy(base)
    for branch, status in ((answered, "answered"), (abstention, "insufficient_evidence")):
        status_schema = branch["properties"]["status"]
        status_schema.pop("enum")
        status_schema.pop("type")  # A string const already enforces its type.
        status_schema["const"] = status
    answered["properties"]["claims"].update(minItems=1, items=claim)
    abstention["properties"]["claims"]["maxItems"] = 0
    # No items can exist in an empty array, so its item schema is unreachable.
    abstention["properties"]["claims"].pop("items")
    abstention["properties"]["unanswered"]["minItems"] = 1
    return {"anyOf": [answered, abstention]}


@dataclass(frozen=True)
class GenerationRequest:
    system: str
    user: str
    schema: dict[str, Any]

    @property
    def budget_units(self) -> int:
        # Prompt budget is enforced in UTF-8 bytes (via GenerationConfig.input_budget,
        # NOT a model tokenizer), including compact JSON schema bytes sent to providers.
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
