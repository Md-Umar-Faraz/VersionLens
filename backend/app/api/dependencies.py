"""Lazy answer-service composition and per-process admission control."""

import asyncio
from collections.abc import Callable

from fastapi import Request
from sqlalchemy import Engine

from app.core.config import Settings
from app.database.connection import create_database_engine
from app.database.contracts import CorpusScope
from app.database.postgres import PostgresVectorRepository
from app.retrieval import HybridSearch, KeywordSearch, SemanticSearch
from app.services.answers import AnswerResult, AnswerService
from app.services.embeddings.local import SentenceTransformerProvider
from app.services.generation.errors import AnswerBusy, GenerationUnavailable
from app.services.generation.ollama import OllamaProvider


class AnswerRuntime:
    """One request at a time, including work continuing after caller cancellation."""

    def __init__(self, settings: Settings, factory: Callable[[], AnswerService] | None = None):
        self.settings = settings
        self.factory = factory or self._build
        self.service: AnswerService | None = None
        self.engine: Engine | None = None
        self.active: asyncio.Task[AnswerResult] | None = None

    def _build(self) -> AnswerService:
        if self.settings.database_url is None:
            raise GenerationUnavailable("Configure the database before requesting answers")
        self.engine = create_database_engine(self.settings)
        repository = PostgresVectorRepository(self.engine)
        embeddings = SentenceTransformerProvider(
            self.settings.embedding_cache_dir,
            self.settings.embedding_batch_size,
        )
        retrieval = HybridSearch(SemanticSearch(embeddings, repository), KeywordSearch(repository))
        return AnswerService(
            retrieval,
            OllamaProvider(self.settings.generation),
            self.settings.generation,
        )

    async def answer(self, question: str, scope: CorpusScope) -> AnswerResult:
        if self.active is not None:
            raise AnswerBusy("An answer request is already active; retry later")
        if self.service is None:
            self.service = self.factory()
        task = asyncio.create_task(self.service.answer(question, scope))
        self.active = task
        task.add_done_callback(self._finished)
        # Cancellation of the HTTP waiter must not release the serial-use
        # embedding provider while its worker thread is still executing.
        return await asyncio.shield(task)

    def _finished(self, task: asyncio.Task[AnswerResult]) -> None:
        if not task.cancelled():
            task.exception()  # Consume failures even if the HTTP caller disconnected.
        self.active = None

    async def close(self) -> None:
        if self.active is not None:
            await asyncio.gather(self.active, return_exceptions=True)
        if self.engine is not None:
            await asyncio.to_thread(self.engine.dispose)


def get_answer_runtime(request: Request) -> AnswerRuntime:
    runtime: AnswerRuntime = request.app.state.answer_runtime
    return runtime
