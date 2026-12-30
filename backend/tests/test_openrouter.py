"""Mocked OpenRouter provider and grounding tests; no real API keys or network."""

import aiohttp
import pytest
from generation_support import CHUNK, SCOPE, retriever, supported
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr, ValidationError

from app.core.config import Settings
from app.main import create_app
from app.retrieval.evidence import build_prompt
from app.services.answers import AnswerService
from app.services.generation.diagnostics import log_generation_failure
from app.services.generation.errors import (
    GenerationError,
    GenerationTimeout,
    GenerationUnavailable,
    InvalidGeneration,
    PromptTooLarge,
)
from app.services.generation.factory import build_generation_provider
from app.services.generation.models import (
    DEFAULT_OPENROUTER_BASE_URL,
    DEFAULT_OPENROUTER_MODEL,
    OPENROUTER_FREE_ROUTER_MODEL,
    GenerationConfig,
    compact_json,
)
from app.services.generation.ollama import OllamaProvider
from app.services.generation.openrouter import OpenRouterProvider

pytestmark = pytest.mark.anyio

FAKE_KEY = "sk-or-v1-test-placeholder-not-real"


@pytest.fixture
def anyio_backend():
    return "asyncio"


def openrouter_config(**updates):
    base = {
        "provider": "openrouter",
        "base_url": DEFAULT_OPENROUTER_BASE_URL,
        "model": DEFAULT_OPENROUTER_MODEL,
    }
    base.update(updates)
    return GenerationConfig(**base)


class FakeResponse:
    def __init__(self, body, status=200, content_type="application/json", headers=None):
        self.body = body if isinstance(body, bytes) else compact_json(body).encode()
        self.status = status
        self.content_type = content_type
        self.headers = headers or {}
        self.content = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def iter_chunked(self, _size):
        for start in range(0, len(self.body), 23):
            yield self.body[start : start + 23]


class FakeSession:
    def __init__(self, response):
        self.response = response
        self.options = {}
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def install_session(monkeypatch, response):
    session = FakeSession(response)

    def factory(**options):
        session.options = options
        return session

    monkeypatch.setattr("app.services.generation.openrouter.aiohttp.ClientSession", factory)
    return session


def chat_completion_body(
    content_obj=None,
    *,
    raw_content=None,
    model=DEFAULT_OPENROUTER_MODEL,
    finish_reason="stop",
    prompt_tokens=320,
    completion_tokens=48,
):
    text = raw_content if raw_content is not None else compact_json(content_obj or supported())
    return {
        "id": "gen-openrouter-test-123",
        "model": model,
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": text},
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        },
    }


async def test_successful_openrouter_response_and_answer_grounding(monkeypatch):
    session = install_session(monkeypatch, FakeResponse(chat_completion_body()))
    config = openrouter_config(validation_retries=1, premise_guard=True)
    provider = OpenRouterProvider(config, SecretStr(FAKE_KEY))
    assert FAKE_KEY not in repr(provider)

    result = await AnswerService(retriever(), provider, config).answer("How?", SCOPE)
    assert result.status == "answered"
    assert result.claims[0].text == CHUNK.content
    assert result.citations[0].chunk == CHUNK
    assert result.generation is not None
    assert result.generation.model == DEFAULT_OPENROUTER_MODEL
    assert result.generation.prompt_tokens == 320
    assert result.generation.output_tokens == 48
    assert len(result.generation.model_digest) == 64

    assert len(session.calls) == 1
    method, url, kwargs = session.calls[0]
    assert method == "POST"
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    assert kwargs["allow_redirects"] is False
    assert kwargs["headers"]["Authorization"] == f"Bearer {FAKE_KEY}"
    assert kwargs["headers"]["X-Title"] == "VersionLens"
    payload = kwargs["json"]
    assert payload["model"] == DEFAULT_OPENROUTER_MODEL
    assert payload["stream"] is False
    assert payload["temperature"] == 0
    assert payload["max_tokens"] == config.output_tokens
    assert "response_format" not in payload
    assert "reasoning" not in payload
    assert session.options["trust_env"] is False
    assert session.options["auto_decompress"] is False
    assert isinstance(session.options["cookie_jar"], aiohttp.DummyCookieJar)


async def test_openrouter_accepts_base_model_name_without_free_suffix(monkeypatch):
    base_name = DEFAULT_OPENROUTER_MODEL.removesuffix(":free")
    install_session(monkeypatch, FakeResponse(chat_completion_body(model=base_name)))
    provider = OpenRouterProvider(openrouter_config(), SecretStr(FAKE_KEY))
    generated = await provider.generate(build_prompt("q", SCOPE, []))
    assert generated.model == DEFAULT_OPENROUTER_MODEL


@pytest.mark.parametrize("api_key", [None, SecretStr(""), SecretStr("   ")])
async def test_missing_api_key_fails_before_http(monkeypatch, api_key):
    session = install_session(monkeypatch, FakeResponse(chat_completion_body()))
    provider = OpenRouterProvider(openrouter_config(), api_key)
    with pytest.raises(GenerationUnavailable, match="OPENROUTER_API_KEY is not configured"):
        await provider.generate(build_prompt("q", SCOPE, []))
    assert not session.calls


@pytest.mark.parametrize(
    "status,body,expected_msg",
    [
        (401, {"error": {"message": f"secret {FAKE_KEY}"}}, "authentication failed (HTTP 401)"),
        (403, {"error": {"message": f"secret {FAKE_KEY}"}}, "authentication failed (HTTP 403)"),
        (
            403,
            {"error": {"message": "Blocked by data policy settings"}},
            "privacy policy blocked request (HTTP 403)",
        ),
        (402, {"error": {"message": "Insufficient credits"}}, "credit limit exceeded (HTTP 402)"),
        (429, {"error": {"message": "rate limit"}}, "rate limit exceeded (HTTP 429)"),
        (
            404,
            {"error": {"message": "No endpoints found matching your data policy (Free model)"}},
            "privacy policy blocked free model (HTTP 404)",
        ),
        (
            404,
            {"error": {"message": "No endpoints found for model"}},
            "model routing failed or model not found (HTTP 404)",
        ),
        (502, {}, "upstream service unavailable (HTTP 502)"),
        (503, {}, "upstream service unavailable (HTTP 503)"),
        (504, {}, "upstream service unavailable (HTTP 504)"),
    ],
)
async def test_error_classifications_preserve_status_and_redact_secrets(
    monkeypatch, status, body, expected_msg
):
    install_session(monkeypatch, FakeResponse(body, status=status))
    provider = OpenRouterProvider(openrouter_config(), SecretStr(FAKE_KEY))
    with pytest.raises(GenerationUnavailable) as caught:
        await provider.generate(build_prompt("q", SCOPE, []))
    assert expected_msg in str(caught.value)
    assert FAKE_KEY not in str(caught.value)
    assert "secret" not in str(caught.value)


async def test_timeout_maps_to_generation_timeout(monkeypatch):
    install_session(monkeypatch, TimeoutError())
    provider = OpenRouterProvider(openrouter_config(timeout_seconds=1), SecretStr(FAKE_KEY))
    with pytest.raises(GenerationTimeout, match="timed out"):
        await provider.generate(build_prompt("q", SCOPE, []))


async def test_connection_error_maps_to_unavailable(monkeypatch):
    install_session(monkeypatch, aiohttp.ClientConnectionError())
    provider = OpenRouterProvider(openrouter_config(), SecretStr(FAKE_KEY))
    with pytest.raises(GenerationUnavailable):
        await provider.generate(build_prompt("q", SCOPE, []))


async def test_other_http_error_maps_to_generation_error(monkeypatch):
    install_session(monkeypatch, FakeResponse({"error": "bad"}, status=400))
    provider = OpenRouterProvider(openrouter_config(), SecretStr(FAKE_KEY))
    with pytest.raises(GenerationError, match=r"rejected the request \(HTTP 400\)"):
        await provider.generate(build_prompt("q", SCOPE, []))


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(b"not-json"),
        FakeResponse(b'{"choices":[],"choices":[]}'),
        FakeResponse({"error": {"message": "provider error"}}),
        FakeResponse(chat_completion_body(), content_type="text/html"),
        FakeResponse(chat_completion_body(), headers={"Content-Encoding": "gzip"}),
        FakeResponse(b" " * 262145),
        FakeResponse(chat_completion_body(model="other/model:free")),
        FakeResponse(chat_completion_body(finish_reason="length")),
        FakeResponse({"id": "1", "model": DEFAULT_OPENROUTER_MODEL, "choices": []}),
        FakeResponse(
            {
                "id": "1",
                "model": DEFAULT_OPENROUTER_MODEL,
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ok", "tool_calls": [{}]},
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        ),
        FakeResponse(chat_completion_body(prompt_tokens=0)),
        FakeResponse(chat_completion_body(completion_tokens=999)),
        FakeResponse(chat_completion_body(prompt_tokens=9000)),
    ],
)
async def test_malformed_openrouter_responses_rejected(monkeypatch, response, caplog):
    install_session(monkeypatch, response)
    provider = OpenRouterProvider(openrouter_config(), SecretStr(FAKE_KEY))
    with pytest.raises(InvalidGeneration) as caught:
        await provider.generate(build_prompt("q", SCOPE, []))
    log_generation_failure(caught.value)
    assert FAKE_KEY not in str(caught.value)
    assert FAKE_KEY not in caplog.text


async def test_invalid_citations_rejected_strictly(monkeypatch):
    bad = {
        "status": "answered",
        "claims": [{"quote": CHUNK.content, "evidence_ids": ["E9"]}],
        "unanswered": [],
    }
    install_session(monkeypatch, FakeResponse(chat_completion_body(bad)))
    config = openrouter_config()
    provider = OpenRouterProvider(config, SecretStr(FAKE_KEY))
    with pytest.raises(InvalidGeneration) as caught:
        await AnswerService(retriever(), provider, config).answer("How?", SCOPE)
    assert str(caught.value.__cause__) == "Unknown evidence ID"


@pytest.mark.parametrize(
    "body",
    [
        chat_completion_body(
            {
                "status": "answered",
                "claims": [{"quote": "Paraphrased asyncio summary.", "evidence_ids": ["E1"]}],
                "unanswered": [],
            }
        ),
        chat_completion_body(
            {
                "status": "answered",
                "claims": [{"quote": CHUNK.content.replace(" ", "  "), "evidence_ids": ["E1"]}],
                "unanswered": [],
            }
        ),
        chat_completion_body(raw_content="```json\n" + compact_json(supported()) + "\n```"),
    ],
)
async def test_invalid_quotations_and_markdown_fences_rejected_strictly(monkeypatch, body):
    install_session(monkeypatch, FakeResponse(body))
    config = openrouter_config()
    provider = OpenRouterProvider(config, SecretStr(FAKE_KEY))
    with pytest.raises(InvalidGeneration):
        await AnswerService(retriever(), provider, config).answer("How?", SCOPE)


async def test_openrouter_prompt_budget_rejected_before_http(monkeypatch):
    session = install_session(monkeypatch, FakeResponse(chat_completion_body()))
    provider = OpenRouterProvider(openrouter_config(), SecretStr(FAKE_KEY))
    with pytest.raises(PromptTooLarge):
        await provider.generate(build_prompt("x" * 10000, SCOPE, []))
    assert not session.calls


def test_provider_selection_and_settings_env_loading(monkeypatch, tmp_path):
    ollama = build_generation_provider(GenerationConfig())
    assert isinstance(ollama, OllamaProvider)

    or_cfg = openrouter_config()
    openrouter = build_generation_provider(or_cfg, SecretStr(FAKE_KEY))
    assert isinstance(openrouter, OpenRouterProvider)
    assert FAKE_KEY not in repr(openrouter)

    with pytest.raises(ValueError, match="provider='openrouter'"):
        OpenRouterProvider(GenerationConfig(), SecretStr(FAKE_KEY))

    with pytest.raises(ValidationError):
        GenerationConfig(
            provider="openrouter",
            base_url="http://openrouter.ai/api/v1",
            model=DEFAULT_OPENROUTER_MODEL,
        )
    with pytest.raises(ValidationError):
        GenerationConfig(
            provider="openrouter",
            base_url="https://evil.example/api/v1",
            model=DEFAULT_OPENROUTER_MODEL,
        )
    with pytest.raises(ValidationError):
        GenerationConfig(
            provider="openrouter",
            base_url=DEFAULT_OPENROUTER_BASE_URL,
            model="invalid-model-without-slash",
        )

    env_file = tmp_path / ".env"
    env_file.write_text(
        f"VERSIONLENS_GENERATION__PROVIDER=openrouter\nOPENROUTER_API_KEY={FAKE_KEY}\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=env_file)
    assert settings.generation.provider == "openrouter"
    assert settings.generation.base_url == DEFAULT_OPENROUTER_BASE_URL
    assert settings.generation.model == DEFAULT_OPENROUTER_MODEL
    assert settings.openrouter_api_key is not None
    assert settings.openrouter_api_key.get_secret_value() == FAKE_KEY
    assert FAKE_KEY not in repr(settings)

    monkeypatch.setenv("VERSIONLENS_GENERATION__PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "   ")
    blank = Settings(_env_file=None)
    assert blank.openrouter_api_key is None


async def test_health_ready_reports_openrouter_without_probing_ollama(monkeypatch):
    from app.database.health import DatabaseReadiness

    db_ready = DatabaseReadiness("ready", "ready", "0.8.7", "ready", "0002", "0002")
    monkeypatch.setattr("app.api.health.check_database_readiness", lambda _s: db_ready)

    async def fail_ollama(_cfg):
        raise AssertionError("Ollama must not be probed when provider=openrouter")

    monkeypatch.setattr("app.api.health.check_ollama_readiness", fail_ollama)
    app = create_app(
        Settings(
            _env_file=None,
            generation=openrouter_config(),
            openrouter_api_key=SecretStr(FAKE_KEY),
        )
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1/health/ready")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ready"
    assert data["dependencies"]["openrouter"] == {
        "status": "ready",
        "model_configured": DEFAULT_OPENROUTER_MODEL,
        "api_key_configured": True,
    }
    assert data["dependencies"]["ollama"] == {
        "status": "unavailable",
        "model_configured": "qwen3:4b",
        "model_available": False,
    }
    assert FAKE_KEY not in response.text


@pytest.mark.parametrize(
    "routed_model",
    [
        "nvidia/nemotron-3.5-lightning:free",
        "meta-llama/llama-3.3-70b-instruct:free",
        "google/gemma-3-27b-it:free",
    ],
)
async def test_free_router_accepts_and_records_actual_routed_model(monkeypatch, routed_model):
    session = install_session(monkeypatch, FakeResponse(chat_completion_body(model=routed_model)))
    config = openrouter_config(model=OPENROUTER_FREE_ROUTER_MODEL)
    provider = OpenRouterProvider(config, SecretStr(FAKE_KEY))
    result = await AnswerService(retriever(), provider, config).answer("How?", SCOPE)
    assert result.status == "answered"
    assert result.generation is not None
    assert result.generation.model == routed_model
    assert result.claims[0].text == CHUNK.content
    assert result.citations[0].chunk == CHUNK
    assert len(session.calls) == 1
    assert session.calls[0][2]["json"]["model"] == OPENROUTER_FREE_ROUTER_MODEL
    assert session.calls[0][2]["json"]["reasoning"] == {"effort": "none"}
    assert "exclude" not in session.calls[0][2]["json"]["reasoning"]
    assert session.calls[0][2]["json"]["max_tokens"] == 768


@pytest.mark.parametrize("bad_model", [None, "", "   ", "noslash", "bad model/id", "a/b\nc", 123])
async def test_free_router_rejects_missing_or_malformed_returned_model(monkeypatch, bad_model):
    body = chat_completion_body()
    body["model"] = bad_model
    install_session(monkeypatch, FakeResponse(body))
    config = openrouter_config(model=OPENROUTER_FREE_ROUTER_MODEL)
    provider = OpenRouterProvider(config, SecretStr(FAKE_KEY))
    with pytest.raises(InvalidGeneration, match="unexpected model"):
        await provider.generate(build_prompt("q", SCOPE, []))


async def test_free_router_never_falls_back_to_paid_model_on_error(monkeypatch):
    session = install_session(monkeypatch, FakeResponse({}, status=503))
    config = openrouter_config(model=OPENROUTER_FREE_ROUTER_MODEL, validation_retries=1)
    provider = OpenRouterProvider(config, SecretStr(FAKE_KEY))
    with pytest.raises(GenerationUnavailable, match="upstream service unavailable \\(HTTP 503\\)"):
        await AnswerService(retriever(), provider, config).answer("How?", SCOPE)
    assert len(session.calls) == 1
    assert session.calls[0][2]["json"]["model"] == OPENROUTER_FREE_ROUTER_MODEL
    assert session.calls[0][2]["json"]["reasoning"] == {"effort": "none"}
    assert "exclude" not in session.calls[0][2]["json"]["reasoning"]
    assert session.calls[0][2]["json"]["max_tokens"] == 768


async def test_free_router_preserves_strict_citation_and_quote_validation(monkeypatch):
    bad_cit = {
        "status": "answered",
        "claims": [{"quote": CHUNK.content, "evidence_ids": ["E9"]}],
        "unanswered": [],
    }
    install_session(
        monkeypatch,
        FakeResponse(chat_completion_body(bad_cit, model="meta-llama/llama-3.3-70b-instruct:free")),
    )
    config = openrouter_config(model=OPENROUTER_FREE_ROUTER_MODEL)
    provider = OpenRouterProvider(config, SecretStr(FAKE_KEY))
    with pytest.raises(InvalidGeneration) as caught:
        await AnswerService(retriever(), provider, config).answer("How?", SCOPE)
    assert str(caught.value.__cause__) == "Unknown evidence ID"

    bad_quote = {
        "status": "answered",
        "claims": [{"quote": "Paraphrased summary text.", "evidence_ids": ["E1"]}],
        "unanswered": [],
    }
    install_session(
        monkeypatch,
        FakeResponse(
            chat_completion_body(bad_quote, model="meta-llama/llama-3.3-70b-instruct:free")
        ),
    )
    with pytest.raises(InvalidGeneration):
        await AnswerService(retriever(), provider, config).answer("How?", SCOPE)


@pytest.mark.parametrize(
    "body,expected_meta",
    [
        (
            {
                "id": "gen-1",
                "model": "nvidia/nemotron-3.5-lightning:free",
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": ""},
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 768},
            },
            {
                "model": "nvidia/nemotron-3.5-lightning:free",
                "choices_missing_or_empty": False,
                "finish_reason": "length",
                "role_valid": True,
                "tool_calls_present": False,
                "content_empty": True,
            },
        ),
        (
            {
                "id": "gen-2",
                "model": "meta-llama/llama-3.3-70b-instruct:free",
                "choices": [],
            },
            {
                "model": "meta-llama/llama-3.3-70b-instruct:free",
                "choices_missing_or_empty": True,
                "finish_reason": "missing",
                "role_valid": False,
                "tool_calls_present": False,
                "content_empty": True,
            },
        ),
        (
            {
                "id": "gen-3",
                "model": "google/gemma-3-27b-it:free",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "PRIVATE_CONTENT",
                            "tool_calls": [{"arguments": "SECRET_TOOL_ARG"}],
                        },
                    }
                ],
            },
            {
                "model": "google/gemma-3-27b-it:free",
                "choices_missing_or_empty": False,
                "finish_reason": "tool_calls",
                "role_valid": True,
                "tool_calls_present": True,
                "content_empty": False,
            },
        ),
        (
            {
                "id": "gen-4",
                "model": "google/gemma-3-27b-it:free",
                "choices": [
                    {
                        "finish_reason": "UNTRUSTED_INJECTION\nline",
                        "message": {"role": "system", "content": "PRIVATE_PROMPT_ECHO"},
                    }
                ],
            },
            {
                "model": "google/gemma-3-27b-it:free",
                "choices_missing_or_empty": False,
                "finish_reason": "other",
                "role_valid": False,
                "tool_calls_present": False,
                "content_empty": False,
            },
        ),
    ],
)
async def test_envelope_mismatch_diagnostic_is_allowlisted_and_redacted(
    monkeypatch, body, expected_meta, caplog
):
    import json

    install_session(monkeypatch, FakeResponse(body))
    config = openrouter_config(model=OPENROUTER_FREE_ROUTER_MODEL)
    provider = OpenRouterProvider(config, SecretStr(FAKE_KEY))
    with pytest.raises(InvalidGeneration) as caught:
        await provider.generate(build_prompt("q", SCOPE, []))
    log_generation_failure(caught.value)
    record = json.loads(caplog.records[-1].getMessage().split("diagnostic=", 1)[1])
    assert record["failure_stage"] == "response_envelope"
    assert record["response_envelope_mismatch"] == expected_meta
    for forbidden in (
        FAKE_KEY,
        "PRIVATE_CONTENT",
        "SECRET_TOOL_ARG",
        "UNTRUSTED_INJECTION",
        "PRIVATE_PROMPT_ECHO",
    ):
        assert forbidden not in caplog.text


def test_arbitrary_envelope_mismatch_attribute_is_ignored(caplog):
    error = InvalidGeneration("OpenRouter returned an incomplete or unexpected completion")
    error.envelope_mismatch = {"finish_reason": "PRIVATE_ARBITRARY"}
    log_generation_failure(error)
    assert "PRIVATE_ARBITRARY" not in caplog.text
    assert "response_envelope_mismatch" not in caplog.text


async def test_free_router_reasoning_rejection_is_classified_without_retry(monkeypatch):
    session = install_session(
        monkeypatch,
        FakeResponse(
            {"error": {"message": f"Reasoning effort none not supported {FAKE_KEY}"}},
            status=400,
        ),
    )
    config = openrouter_config(model=OPENROUTER_FREE_ROUTER_MODEL, validation_retries=1)
    provider = OpenRouterProvider(config, SecretStr(FAKE_KEY))
    with pytest.raises(
        GenerationError, match=r"model rejected reasoning parameter \(HTTP 400\)"
    ) as caught:
        await AnswerService(retriever(), provider, config).answer("How?", SCOPE)
    assert FAKE_KEY not in str(caught.value)
    assert len(session.calls) == 1


@pytest.mark.parametrize("effort", ["none", "low"])
async def test_pinned_model_sends_reasoning_only_when_configured(monkeypatch, effort):
    pinned = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"
    session = install_session(monkeypatch, FakeResponse(chat_completion_body(model=pinned)))
    enabled = openrouter_config(model=pinned, reasoning_effort=effort)
    await OpenRouterProvider(enabled, SecretStr(FAKE_KEY)).generate(build_prompt("q", SCOPE, []))
    assert session.calls[0][2]["json"]["reasoning"] == {"effort": effort}

    session_off = install_session(monkeypatch, FakeResponse(chat_completion_body(model=pinned)))
    disabled = openrouter_config(model=pinned, reasoning_effort=None)
    await OpenRouterProvider(disabled, SecretStr(FAKE_KEY)).generate(build_prompt("q", SCOPE, []))
    assert "reasoning" not in session_off.calls[0][2]["json"]


def test_reasoning_effort_validation_and_env_parsing(monkeypatch):
    with pytest.raises(ValidationError):
        openrouter_config(reasoning_effort="invalid")
    with pytest.raises(ValidationError, match="only supported for OpenRouter"):
        GenerationConfig(provider="ollama", reasoning_effort="none")

    monkeypatch.setenv("VERSIONLENS_GENERATION__PROVIDER", "openrouter")
    monkeypatch.setenv("VERSIONLENS_GENERATION__REASONING_EFFORT", "none")
    settings = Settings(_env_file=None)
    assert settings.generation.reasoning_effort == "none"

    monkeypatch.setenv("VERSIONLENS_GENERATION__REASONING_EFFORT", "   ")
    blank = Settings(_env_file=None)
    assert blank.generation.reasoning_effort is None


async def test_openrouter_explicit_4096_context_rejects_5000_prompt_tokens(monkeypatch):
    from app.services.generation.models import GenerationRequest

    default_cfg = openrouter_config()
    assert default_cfg.context_tokens == 8192
    assert default_cfg.input_budget == 6912

    compact_cfg = default_cfg.model_copy(update={"context_tokens": 4096})
    assert compact_cfg.input_budget == 2816
    install_session(monkeypatch, FakeResponse(chat_completion_body(prompt_tokens=5000)))
    provider = OpenRouterProvider(compact_cfg, SecretStr(FAKE_KEY))
    with pytest.raises(InvalidGeneration):
        await provider.generate(GenerationRequest("system", "question", "{}"))
