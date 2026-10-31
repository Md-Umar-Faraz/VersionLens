"""Offline generation fixtures: no models, sockets or external credentials."""

from dataclasses import replace
from unittest.mock import Mock

from embedding_support import PROFILE, make_chunks

from app.database.contracts import prepare_plan
from app.retrieval.models import HybridConfig, HybridHit, HybridResult
from app.services.generation.models import GenerationResult, compact_json

CHUNK = make_chunks("Use asyncio.create_task to schedule a coroutine.")[0]
SCOPE = prepare_plan([CHUNK], PROFILE, "answers-test").scope


def retrieval(chunks=(CHUNK,), scope=SCOPE):
    return HybridResult(
        scope,
        HybridConfig(),
        tuple(
            HybridHit(chunk, index + 1, 0.02, index + 1, None, 0.9, None)
            for index, chunk in enumerate(chunks)
        ),
    )


def retriever(result=None):
    mock = Mock()
    mock.search.return_value = result if result is not None else retrieval()
    return mock


def supported():
    return {
        "status": "answered",
        "claims": [
            {
                "text": "Schedule a coroutine with asyncio.create_task.",
                "supports": [{"evidence_id": "E1", "quote": CHUNK.content}],
            }
        ],
        "unanswered": [],
    }


class FakeGenerator:
    def __init__(self, value=None, error=None):
        self.value = supported() if value is None else value
        self.error = error
        self.calls = []

    async def generate(self, request):
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        return GenerationResult(compact_json(self.value), "qwen3:4b", "a" * 64, 100, 50)


def changed_scope(**updates):
    return type(SCOPE)(**(SCOPE.model_dump() | updates))


def changed_chunk(**updates):
    return replace(CHUNK, **updates)
