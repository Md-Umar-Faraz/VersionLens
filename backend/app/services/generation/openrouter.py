"""Bounded OpenRouter OpenAI-compatible chat completions adapter.

Never enforces server-side JSON schema formatting; callers must keep strict
Pydantic and verbatim citation validation enabled.
"""

import asyncio
import hashlib
from typing import Any

import aiohttp
from pydantic import SecretStr

from app.services.generation.diagnostics import build_envelope_mismatch
from app.services.generation.errors import (
    GenerationError,
    GenerationTimeout,
    GenerationUnavailable,
    InvalidGeneration,
    PromptTooLarge,
)
from app.services.generation.models import (
    OPENROUTER_FREE_ROUTER_MODEL,
    GenerationConfig,
    GenerationRequest,
    GenerationResult,
    compact_json,
    is_valid_openrouter_model,
    strict_json,
)


class OpenRouterProvider:
    def __init__(self, config: GenerationConfig, api_key: SecretStr | None):
        if config.provider != "openrouter":
            raise ValueError("OpenRouterProvider requires provider='openrouter'")
        self.config = config
        self._api_key = api_key

    def __repr__(self) -> str:
        configured = self._api_key is not None and bool(self._api_key.get_secret_value().strip())
        return (
            f"OpenRouterProvider(model={self.config.model!r}, "
            f"base_url={self.config.base_url!r}, key_configured={configured!r})"
        )

    def _read_api_key(self) -> str:
        if self._api_key is None:
            raise GenerationUnavailable("OPENROUTER_API_KEY is not configured")
        token = self._api_key.get_secret_value().strip()
        if not token:
            raise GenerationUnavailable("OPENROUTER_API_KEY is not configured")
        if any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in token):
            raise GenerationUnavailable("OPENROUTER_API_KEY contains invalid characters")
        return token

    async def _safe_error_hint(self, response: aiohttp.ClientResponse) -> str:
        """Extract a strictly bounded, secret-free error category hint from non-200 JSON."""
        try:
            body = bytearray()
            async for part in response.content.iter_chunked(2048):
                body.extend(part)
                if len(body) >= 4096:
                    break
            if not body:
                return ""
            parsed = strict_json(bytes(body))
            if not isinstance(parsed, dict):
                return ""
            err = parsed.get("error")
            raw_message = err.get("message") if isinstance(err, dict) else None
            if not isinstance(raw_message, str):
                return ""
            lowered = raw_message.casefold()
            if "data policy" in lowered or "privacy" in lowered or "publication" in lowered:
                return "privacy_policy"
            if "no endpoints" in lowered or "not found" in lowered or "routing" in lowered:
                return "model_routing"
            if "credit" in lowered or "insufficient" in lowered or "balance" in lowered:
                return "credit_limit"
            if "rate" in lowered or "too many" in lowered:
                return "rate_limit"
            if "reasoning" in lowered or "effort" in lowered:
                return "reasoning_unsupported"
            if "auth" in lowered or "api key" in lowered or "unauthorized" in lowered:
                return "authentication"
            if "overload" in lowered or "capacity" in lowered or "unavailable" in lowered:
                return "upstream_unavailable"
            return ""
        except Exception:
            return ""

    async def _post_completion(
        self,
        session: aiohttp.ClientSession,
        api_key: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "X-Title": "VersionLens",
        }
        async with session.request(
            "POST",
            self.config.base_url + "/chat/completions",
            headers=headers,
            json=payload,
            allow_redirects=False,
        ) as response:
            status = response.status
            if status != 200:
                hint = await self._safe_error_hint(response)
                if status in {401, 403}:
                    if hint == "privacy_policy":
                        raise GenerationUnavailable(
                            f"OpenRouter privacy policy blocked request (HTTP {status})"
                        )
                    raise GenerationUnavailable(f"OpenRouter authentication failed (HTTP {status})")
                if status == 402 or hint == "credit_limit":
                    raise GenerationUnavailable(f"OpenRouter credit limit exceeded (HTTP {status})")
                if status == 429 or hint == "rate_limit":
                    raise GenerationUnavailable(f"OpenRouter rate limit exceeded (HTTP {status})")
                if status == 404:
                    if hint == "privacy_policy":
                        raise GenerationUnavailable(
                            "OpenRouter privacy policy blocked free model (HTTP 404)"
                        )
                    raise GenerationUnavailable(
                        "OpenRouter model routing failed or model not found (HTTP 404)"
                    )
                if status in {502, 503, 504}:
                    raise GenerationUnavailable(
                        f"OpenRouter upstream service unavailable (HTTP {status})"
                    )
                if hint == "reasoning_unsupported":
                    raise GenerationError(
                        f"OpenRouter model rejected reasoning parameter (HTTP {status})"
                    )
                raise GenerationError(f"OpenRouter rejected the request (HTTP {status})")
            if (
                response.content_type != "application/json"
                or response.headers.get("Content-Encoding", "identity").lower() != "identity"
            ):
                raise InvalidGeneration("OpenRouter returned an unsupported response format")
            body = bytearray()
            async for part in response.content.iter_chunked(8192):
                body.extend(part)
                if len(body) > self.config.response_bytes:
                    raise InvalidGeneration("OpenRouter response exceeded the size limit")
            parsed = strict_json(bytes(body))
            if not isinstance(parsed, dict) or "error" in parsed:
                raise InvalidGeneration("OpenRouter returned an invalid response")
            return parsed

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        if request.budget_units > self.config.input_budget:
            raise PromptTooLarge("Prompt exceeds the configured conservative input budget")
        api_key = self._read_api_key()
        # Free Nemotron endpoints do not enforce response_format JSON schema, so include
        # the exact schema contract directly in the system prompt and validate strictly locally.
        system_content = (
            f"{request.system} Return raw JSON only (no markdown fences) matching schema: "
            f"{compact_json(request.schema)}"
        )
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_content},
                {"role": "user", "content": request.user},
            ],
            "temperature": 0,
            "max_tokens": self.config.output_tokens,
            "stream": False,
        }
        if self.config.reasoning_effort is not None:
            payload["reasoning"] = {"effort": self.config.reasoning_effort}
        elif self.config.model == OPENROUTER_FREE_ROUTER_MODEL:
            payload["reasoning"] = {"effort": "none"}
        try:
            async with asyncio.timeout(self.config.timeout_seconds):
                async with aiohttp.ClientSession(
                    trust_env=False,
                    cookie_jar=aiohttp.DummyCookieJar(),
                    auto_decompress=False,
                    timeout=aiohttp.ClientTimeout(
                        total=self.config.timeout_seconds,
                        connect=min(5, self.config.timeout_seconds),
                        sock_read=self.config.timeout_seconds,
                    ),
                ) as session:
                    data = await self._post_completion(session, api_key, payload)
            return self._normalize_response(data)
        except GenerationError:
            raise
        except TimeoutError as error:
            raise GenerationTimeout("OpenRouter generation timed out") from error
        except aiohttp.ClientError as error:
            raise GenerationUnavailable("Unable to communicate with OpenRouter") from error
        except (ValueError, TypeError, KeyError, RecursionError) as error:
            raise InvalidGeneration("OpenRouter returned malformed response data") from error

    def _normalize_response(self, data: dict[str, Any]) -> GenerationResult:
        response_model = data.get("model")
        if self.config.model == OPENROUTER_FREE_ROUTER_MODEL:
            if not is_valid_openrouter_model(response_model):
                raise InvalidGeneration("OpenRouter returned an unexpected model")
            assert isinstance(response_model, str)
            resolved_model = response_model
        else:
            allowed_models = {self.config.model, self.config.model.removesuffix(":free")}
            if not isinstance(response_model, str) or response_model not in allowed_models:
                raise InvalidGeneration("OpenRouter returned an unexpected model")
            resolved_model = self.config.model
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            error = InvalidGeneration("OpenRouter returned an incomplete or unexpected completion")
            error.envelope_mismatch = build_envelope_mismatch(  # type: ignore[attr-defined]
                model=response_model,
                choices_missing_or_empty=True,
            )
            raise error
        choice = choices[0]
        message = choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        finish_reason = choice.get("finish_reason")
        role_valid = isinstance(message, dict) and message.get("role") == "assistant"
        tool_calls_present = isinstance(message, dict) and bool(message.get("tool_calls"))
        content_empty = not isinstance(content, str) or not content.strip()
        if finish_reason != "stop" or not role_valid or tool_calls_present or content_empty:
            error = InvalidGeneration("OpenRouter returned an incomplete or unexpected completion")
            error.envelope_mismatch = build_envelope_mismatch(  # type: ignore[attr-defined]
                model=response_model,
                choices_missing_or_empty=False,
                finish_reason=finish_reason,
                role_valid=role_valid,
                tool_calls_present=tool_calls_present,
                content_empty=content_empty,
            )
            raise error
        assert isinstance(content, str)
        usage = data.get("usage")
        if not isinstance(usage, dict):
            raise InvalidGeneration("OpenRouter returned invalid token usage or exceeded context")
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        if (
            type(prompt_tokens) is not int
            or type(completion_tokens) is not int
            or prompt_tokens <= 0
            or completion_tokens <= 0
            or prompt_tokens > self.config.context_tokens
            or completion_tokens > self.config.output_tokens
        ):
            raise InvalidGeneration("OpenRouter returned invalid token usage or exceeded context")
        response_id = data.get("id")
        id_text = response_id if isinstance(response_id, str) else ""
        digest = hashlib.sha256(f"{response_model}:{id_text}".encode()).hexdigest()
        return GenerationResult(
            content=content,
            model=resolved_model,
            model_digest=digest,
            prompt_tokens=prompt_tokens,
            output_tokens=completion_tokens,
        )
