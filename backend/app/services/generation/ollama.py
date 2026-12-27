"""Bounded Ollama HTTP adapter. Never pulls models or calls external APIs."""

import asyncio
import re
from typing import Any, Literal

import aiohttp

from app.services.generation.errors import (
    GenerationError,
    GenerationTimeout,
    GenerationUnavailable,
    InvalidGeneration,
    PromptTooLarge,
)
from app.services.generation.models import (
    GenerationConfig,
    GenerationRequest,
    GenerationResult,
    strict_json,
)


class OllamaProvider:
    def __init__(self, config: GenerationConfig):
        self.config = config

    async def _request(
        self,
        session: aiohttp.ClientSession,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        async with session.request(
            method,
            self.config.base_url + path,
            json=payload,
            allow_redirects=False,
        ) as response:
            if response.status in {404, 503}:
                raise GenerationUnavailable("Configured local Ollama model or service unavailable")
            if response.status != 200:
                raise GenerationError("Ollama rejected the request")
            if (
                response.content_type != "application/json"
                or response.headers.get("Content-Encoding", "identity") != "identity"
            ):
                raise InvalidGeneration("Ollama returned an unsupported response format")
            body = bytearray()
            async for part in response.content.iter_chunked(8192):
                body.extend(part)
                if len(body) > self.config.response_bytes:
                    raise InvalidGeneration("Ollama response exceeded the size limit")
            parsed = strict_json(bytes(body))
            if not isinstance(parsed, dict) or "error" in parsed:
                raise InvalidGeneration("Ollama returned an invalid response")
            return parsed

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        if request.budget_units > self.config.input_budget:
            raise PromptTooLarge("Prompt exceeds the configured conservative input budget")
        try:
            async with asyncio.timeout(self.config.timeout_seconds):
                async with aiohttp.ClientSession(
                    trust_env=False,
                    cookie_jar=aiohttp.DummyCookieJar(),
                    auto_decompress=False,
                    headers={"Accept": "application/json", "Accept-Encoding": "identity"},
                    timeout=aiohttp.ClientTimeout(
                        total=self.config.timeout_seconds,
                        connect=5,
                        sock_read=self.config.timeout_seconds,
                    ),
                ) as session:
                    # Metadata checks neither load weights nor download assets.
                    tags = await self._request(session, "GET", "/api/tags")
                    models = tags.get("models")
                    if not isinstance(models, list):
                        raise InvalidGeneration("Ollama returned malformed model metadata")
                    matches = [
                        m
                        for m in models
                        if isinstance(m, dict) and m.get("name") == self.config.model
                    ]
                    if not matches:
                        raise GenerationUnavailable("Configured model is not installed locally")
                    digest = matches[0].get("digest")
                    if (
                        len(matches) != 1
                        or not isinstance(digest, str)
                        or not re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", digest)
                    ):
                        raise InvalidGeneration("Ollama returned an invalid model identity")
                    info = await self._request(
                        session, "POST", "/api/show", {"model": self.config.model}
                    )
                    if (
                        info.get("remote_host")
                        or info.get("remote_model")
                        or ("completion" not in info.get("capabilities", []))
                    ):
                        raise GenerationUnavailable("A local completion model is required")
                    data = await self._request(
                        session,
                        "POST",
                        "/api/chat",
                        {
                            "model": self.config.model,
                            "messages": [
                                {"role": "system", "content": request.system},
                                {"role": "user", "content": request.user},
                            ],
                            "format": request.schema,
                            "stream": False,
                            "think": False,
                            "keep_alive": self.config.keep_alive,
                            "options": {
                                "temperature": 0,
                                "num_ctx": self.config.context_tokens,
                                "num_predict": self.config.output_tokens,
                            },
                        },
                    )
            message = data.get("message")
            if (
                data.get("done") is not True
                or data.get("done_reason") != "stop"
                or data.get("model") != self.config.model
                or not isinstance(message, dict)
                or message.get("role") != "assistant"
                or message.get("tool_calls")
                or not isinstance(message.get("content"), str)
                or not message["content"].strip()
            ):
                raise InvalidGeneration("Ollama returned an incomplete or unexpected completion")
            prompt, output = data.get("prompt_eval_count"), data.get("eval_count")
            if (
                type(prompt) is not int
                or type(output) is not int
                or prompt <= 0
                or output <= 0
                or prompt + self.config.output_tokens > self.config.context_tokens
                or output > self.config.output_tokens
            ):
                raise InvalidGeneration("Ollama returned invalid token usage or exceeded context")
            return GenerationResult(message["content"], self.config.model, digest, prompt, output)
        except GenerationError:
            raise
        except TimeoutError as error:
            raise GenerationTimeout("Local generation timed out") from error
        except aiohttp.ClientError as error:
            raise GenerationUnavailable("Unable to communicate with local Ollama") from error
        except (ValueError, TypeError, KeyError, RecursionError) as error:
            raise InvalidGeneration("Ollama returned malformed response data") from error


async def check_ollama_readiness(
    config: GenerationConfig,
) -> tuple[Literal["ready", "model_missing", "unavailable"], bool]:
    """Probe local Ollama reachability and configured model presence without loading weights."""
    probe_timeout = min(config.timeout_seconds, 5)
    try:
        async with asyncio.timeout(probe_timeout):
            async with aiohttp.ClientSession(
                trust_env=False,
                cookie_jar=aiohttp.DummyCookieJar(),
                auto_decompress=False,
                headers={"Accept": "application/json", "Accept-Encoding": "identity"},
                timeout=aiohttp.ClientTimeout(
                    total=probe_timeout,
                    connect=min(probe_timeout, 2),
                    sock_read=probe_timeout,
                ),
            ) as session:
                async with session.request(
                    "GET",
                    config.base_url + "/api/tags",
                    allow_redirects=False,
                ) as response:
                    if response.status != 200:
                        return "unavailable", False
                    if (
                        response.content_type != "application/json"
                        or response.headers.get("Content-Encoding", "identity") != "identity"
                    ):
                        return "unavailable", False
                    body = bytearray()
                    async for part in response.content.iter_chunked(8192):
                        body.extend(part)
                        if len(body) > config.response_bytes:
                            return "unavailable", False
                    parsed = strict_json(bytes(body))
    except (TimeoutError, aiohttp.ClientError, ValueError, TypeError, RecursionError):
        return "unavailable", False

    if not isinstance(parsed, dict) or "error" in parsed:
        return "unavailable", False
    models = parsed.get("models")
    if not isinstance(models, list):
        return "unavailable", False
    matches = [
        item
        for item in models
        if isinstance(item, dict)
        and item.get("name") == config.model
        and isinstance(item.get("digest"), str)
        and re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", item["digest"]) is not None
    ]
    if len(matches) == 1:
        return "ready", True
    return "model_missing", False
