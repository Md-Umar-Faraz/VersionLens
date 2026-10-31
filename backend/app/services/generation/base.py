"""Small generation contract: no dependency on Ollama's HTTP response format."""

from typing import Protocol

from app.services.generation.models import GenerationRequest, GenerationResult


class GenerationProvider(Protocol):
    async def generate(self, request: GenerationRequest) -> GenerationResult: ...
