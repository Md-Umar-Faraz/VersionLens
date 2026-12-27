"""Construct the configured generation provider without performing I/O."""

from pydantic import SecretStr

from app.services.generation.base import GenerationProvider
from app.services.generation.models import GenerationConfig
from app.services.generation.ollama import OllamaProvider
from app.services.generation.openrouter import OpenRouterProvider


def build_generation_provider(
    config: GenerationConfig,
    openrouter_api_key: SecretStr | None = None,
) -> GenerationProvider:
    if config.provider == "openrouter":
        return OpenRouterProvider(config, openrouter_api_key)
    return OllamaProvider(config)
