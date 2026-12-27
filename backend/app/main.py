"""Application composition root. Importing this module does not load models or connect to a DB."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import Engine

from app import __version__
from app.api.answers import router as answers_router
from app.api.corpora import router as corpora_router
from app.api.dependencies import AnswerRuntime
from app.api.health import router as health_router
from app.api.security import AnswerAdmissionGuard, SecurityHeadersMiddleware
from app.core.config import Settings
from app.database.connection import create_database_engine


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings if settings is not None else Settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        engine: Engine | None = None
        if settings.database_url is not None:
            try:
                engine = create_database_engine(settings)
            except Exception:
                engine = None
            application.state.db_engine = engine
            if engine is not None:
                application.state.answer_runtime.attach_engine(engine)
        try:
            yield
        finally:
            await application.state.answer_runtime.close()
            if engine is not None:
                await asyncio.to_thread(engine.dispose)
                application.state.db_engine = None

    application = FastAPI(
        title="VersionLens API",
        description="Version-aware documentation intelligence with local, cited answers.",
        version=__version__,
        debug=False,
        lifespan=lifespan,
    )
    application.state.db_engine = None
    application.state.answer_runtime = AnswerRuntime(settings)
    application.state.answer_guard = AnswerAdmissionGuard(
        rate_limit_enabled=settings.answer_rate_limit_enabled,
        per_minute=settings.answer_rate_limit_per_minute,
        per_day=settings.answer_rate_limit_per_day,
        global_daily_cap=settings.answer_global_daily_cap,
    )
    application.state.catalog_settings = settings
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Accept", "Content-Type", "X-API-Key"],
    )
    application.add_middleware(SecurityHeadersMiddleware)
    application.include_router(health_router, prefix="/api/v1")
    application.include_router(answers_router, prefix="/api/v1")
    application.include_router(corpora_router, prefix="/api/v1")
    return application


app = create_app()
