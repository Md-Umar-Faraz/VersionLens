"""Application composition root. Importing this module does not load models or connect to a DB."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.answers import router as answers_router
from app.api.corpora import router as corpora_router
from app.api.dependencies import AnswerRuntime
from app.api.health import router as health_router
from app.core.config import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings if settings is not None else Settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await application.state.answer_runtime.close()

    application = FastAPI(
        title="VersionLens API",
        description="Version-aware documentation intelligence with local, cited answers.",
        version=__version__,
        debug=False,
        lifespan=lifespan,
    )
    application.state.answer_runtime = AnswerRuntime(settings)
    application.state.catalog_settings = settings
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Accept", "Content-Type"],
    )
    application.include_router(health_router, prefix="/api/v1")
    application.include_router(answers_router, prefix="/api/v1")
    application.include_router(corpora_router, prefix="/api/v1")
    return application


app = create_app()
