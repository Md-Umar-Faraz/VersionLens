from copy import deepcopy

import aiohttp
import pytest
from generation_support import SCOPE, supported

from app.retrieval.evidence import build_prompt
from app.services.generation.errors import (
    GenerationError,
    GenerationTimeout,
    GenerationUnavailable,
    InvalidGeneration,
    PromptTooLarge,
)
from app.services.generation.models import GenerationConfig, compact_json, generated_answer_schema
from app.services.generation.ollama import OllamaProvider

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


class Response:
    def __init__(self, body, status=200, content_type="application/json", headers=None):
        self.body = body if isinstance(body, bytes) else compact_json(body).encode()
        self.status, self.content_type = status, content_type
        self.headers = headers or {}
        self.content = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def iter_chunked(self, size):
        for index in range(0, len(self.body), 17):
            yield self.body[index : index + 17]


class Session:
    def __init__(self, responses, **options):
        self.responses, self.options, self.calls = list(responses), options, []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def request(self, method, url, **options):
        self.calls.append((method, url, options))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def completion():
    return {
        "model": "qwen3:4b",
        "done": True,
        "done_reason": "stop",
        "message": {"role": "assistant", "content": compact_json(supported())},
        "prompt_eval_count": 500,
        "eval_count": 100,
    }


def responses():
    return [
        Response({"models": [{"name": "qwen3:4b", "digest": "a" * 64}]}),
        Response({"capabilities": ["completion", "thinking"]}),
        Response(completion()),
    ]


def install(monkeypatch, values):
    session = Session(values)

    def factory(**options):
        session.options = options
        return session

    monkeypatch.setattr("app.services.generation.ollama.aiohttp.ClientSession", factory)
    return session


async def test_bounded_local_nonstreaming_generation(monkeypatch):
    session = install(monkeypatch, responses())
    provider = OllamaProvider(GenerationConfig())
    assert not session.calls
    request = build_prompt("q", SCOPE, [])
    result = await provider.generate(request)
    assert result.model == "qwen3:4b" and result.model_digest == "a" * 64
    assert result.prompt_tokens == 500
    assert [call[1] for call in session.calls] == [
        "http://127.0.0.1:11434/api/tags",
        "http://127.0.0.1:11434/api/show",
        "http://127.0.0.1:11434/api/chat",
    ]
    assert all(call[2]["allow_redirects"] is False for call in session.calls)
    assert session.options["trust_env"] is False and session.options["auto_decompress"] is False
    assert isinstance(session.options["cookie_jar"], aiohttp.DummyCookieJar)
    payload = session.calls[-1][2]["json"]
    assert payload["model"] == "qwen3:4b"
    assert session.calls[1][2]["json"] == {"model": "qwen3:4b"}
    assert payload["stream"] is False and payload["think"] is False and payload["keep_alive"] == 0
    assert payload["options"] == {"temperature": 0, "num_ctx": 4096, "num_predict": 768}
    assert "tools" not in payload
    assert payload["format"] is request.schema
    assert payload["format"] == generated_answer_schema()
    assert all(branch["additionalProperties"] is False for branch in payload["format"]["anyOf"])


@pytest.mark.parametrize(
    "failure,expected",
    [
        (TimeoutError(), GenerationTimeout),
        (aiohttp.ClientConnectionError(), GenerationUnavailable),
        (Response({}, 404), GenerationUnavailable),
        (Response({}, 503), GenerationUnavailable),
        (Response({}, 500), GenerationError),
        (Response({}, 302), GenerationError),
        (Response({}, content_type="text/html"), InvalidGeneration),
        (Response({}, headers={"Content-Encoding": "gzip"}), InvalidGeneration),
        (Response(b"not-json"), InvalidGeneration),
        (Response(b'{"models":[],"models":[]}'), InvalidGeneration),
        (Response(b'{"models":NaN}'), InvalidGeneration),
        (Response([]), InvalidGeneration),
        (Response({"error": "secret details"}), InvalidGeneration),
    ],
)
async def test_http_failure_never_falls_back_or_exposes_body(monkeypatch, failure, expected):
    session = install(monkeypatch, [failure])
    with pytest.raises(expected) as caught:
        await OllamaProvider(GenerationConfig()).generate(build_prompt("q", SCOPE, []))
    assert len(session.calls) == 1 and "secret details" not in str(caught.value)


@pytest.mark.parametrize(
    "body,expected",
    [
        ({"models": []}, GenerationUnavailable),
        ({"models": None}, InvalidGeneration),
        ({"models": [{"name": "qwen3:4b", "digest": "bad"}]}, InvalidGeneration),
    ],
)
async def test_missing_or_invalid_model_metadata(monkeypatch, body, expected):
    session = install(monkeypatch, [Response(body)])
    with pytest.raises(expected):
        await OllamaProvider(GenerationConfig()).generate(build_prompt("q", SCOPE, []))
    assert len(session.calls) == 1


@pytest.mark.parametrize(
    "info",
    [
        {"remote_host": "https://remote", "capabilities": ["completion"]},
        {"remote_model": "remote", "capabilities": ["completion"]},
        {"capabilities": ["embedding"]},
    ],
)
async def test_remote_or_noncompletion_models_rejected(monkeypatch, info):
    session = install(monkeypatch, [responses()[0], Response(info)])
    with pytest.raises(GenerationUnavailable):
        await OllamaProvider(GenerationConfig()).generate(build_prompt("q", SCOPE, []))
    assert len(session.calls) == 2


@pytest.mark.parametrize(
    "updates",
    [
        {"done": False},
        {"done_reason": "length"},
        {"model": "other:1"},
        {"message": {"role": "assistant", "content": ""}},
        {"message": {"role": "assistant", "content": "{}", "tool_calls": [{}]}},
        {"message": {"role": "user", "content": "{}"}},
        {"prompt_eval_count": True},
        {"eval_count": 769},
        {"prompt_eval_count": 4096},
    ],
)
async def test_invalid_completion_rejected(monkeypatch, updates):
    values = responses()
    values[-1] = Response(deepcopy(completion()) | updates)
    session = install(monkeypatch, values)
    message = (
        "Ollama returned invalid token usage or exceeded context"
        if "prompt_eval_count" in updates or "eval_count" in updates
        else "Ollama returned an incomplete or unexpected completion"
    )
    with pytest.raises(InvalidGeneration, match=message):
        await OllamaProvider(GenerationConfig()).generate(build_prompt("q", SCOPE, []))
    assert len(session.calls) == 3


async def test_chunked_oversized_response_fails(monkeypatch):
    install(monkeypatch, [Response(b" " * 262145)])
    with pytest.raises(InvalidGeneration, match="size limit"):
        await OllamaProvider(GenerationConfig()).generate(build_prompt("q", SCOPE, []))


async def test_prompt_budget_rejected_before_http(monkeypatch):
    session = install(monkeypatch, [])
    with pytest.raises(PromptTooLarge):
        await OllamaProvider(GenerationConfig()).generate(build_prompt("x" * 10000, SCOPE, []))
    assert not session.calls


async def test_total_deadline_covers_metadata_and_generation(monkeypatch):
    import asyncio

    class SlowResponse(Response):
        async def __aenter__(self):
            await asyncio.sleep(0.6)
            return self

    session = install(
        monkeypatch,
        [
            SlowResponse({"models": [{"name": "qwen3:4b", "digest": "a" * 64}]}),
            SlowResponse({"capabilities": ["completion"]}),
        ],
    )
    with pytest.raises(GenerationTimeout):
        await OllamaProvider(GenerationConfig(timeout_seconds=1)).generate(
            build_prompt("q", SCOPE, [])
        )
    assert len(session.calls) == 2  # Chat never starts after the shared deadline expires.


async def test_configured_keep_alive_is_forwarded_to_ollama(monkeypatch):
    session = install(monkeypatch, responses())
    provider = OllamaProvider(GenerationConfig(keep_alive=120))
    await provider.generate(build_prompt("q", SCOPE, []))
    assert session.calls[-1][2]["json"]["keep_alive"] == 120
