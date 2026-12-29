"""Process liveness and explicit dependency readiness endpoints."""

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import Engine

from app import __version__
from app.core.config import Settings
from app.database.health import check_database_readiness
from app.services.generation.models import DEFAULT_OLLAMA_MODEL
from app.services.generation.ollama import check_ollama_readiness

router = APIRouter(prefix="/health", tags=["health"])


class LivenessResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: Literal["versionlens-api"] = "versionlens-api"
    version: str


class DatabaseCheck(BaseModel):
    status: Literal["ready", "unconfigured", "unavailable"]


class ExtensionCheck(BaseModel):
    status: Literal["ready", "unavailable", "unknown"]
    version: str | None = None


class MigrationCheck(BaseModel):
    status: Literal["ready", "outdated", "unknown"]
    current_revision: str | None = None
    expected_revision: str | None = None


class OllamaCheck(BaseModel):
    status: Literal["ready", "model_missing", "unavailable"]
    model_configured: str
    model_available: bool = False


class OpenRouterCheck(BaseModel):
    status: Literal["ready", "api_key_missing"]
    model_configured: str
    api_key_configured: bool = False


class ReadinessDependencies(BaseModel):
    database: DatabaseCheck
    pgvector: ExtensionCheck
    migrations: MigrationCheck
    ollama: OllamaCheck
    openrouter: OpenRouterCheck | None = None


class ReadinessResponse(BaseModel):
    status: Literal["ready", "degraded", "unavailable"]
    service: Literal["versionlens-api"] = "versionlens-api"
    version: str
    dependencies: ReadinessDependencies


ReadinessProbe = Callable[[Settings], Awaitable[ReadinessResponse]]

_READINESS_CACHE_TTL_SECONDS = 5.0


class ReadinessCache:
    """Short-TTL readiness cache with lock coalescing to prevent duplicate DB probes."""

    def __init__(
        self,
        ttl_seconds: float = _READINESS_CACHE_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._lock = asyncio.Lock()
        self._cached_at: float | None = None
        self._cached_payload: ReadinessResponse | None = None

    async def get_or_refresh(
        self, fetcher: Callable[[], Awaitable[ReadinessResponse]]
    ) -> ReadinessResponse:
        now = self._clock()
        if (
            self._cached_payload is not None
            and self._cached_at is not None
            and (now - self._cached_at) < self.ttl_seconds
        ):
            return self._cached_payload
        async with self._lock:
            now = self._clock()
            if (
                self._cached_payload is not None
                and self._cached_at is not None
                and (now - self._cached_at) < self.ttl_seconds
            ):
                return self._cached_payload
            payload = await fetcher()
            self._cached_payload = payload
            self._cached_at = self._clock()
            return payload


async def probe_readiness(
    settings: Settings,
    engine: Engine | None = None,
) -> ReadinessResponse:
    if settings.generation.provider == "openrouter":
        db_result = (
            await asyncio.to_thread(check_database_readiness, settings, engine)
            if engine is not None
            else await asyncio.to_thread(check_database_readiness, settings)
        )
        key_configured = settings.openrouter_api_key is not None and bool(
            settings.openrouter_api_key.get_secret_value().strip()
        )
        openrouter_check = OpenRouterCheck(
            status="ready" if key_configured else "api_key_missing",
            model_configured=settings.generation.model,
            api_key_configured=key_configured,
        )
        ollama_status: Literal["ready", "model_missing", "unavailable"] = "unavailable"
        model_available = False
        gen_ready = key_configured
    else:
        db_coro = (
            asyncio.to_thread(check_database_readiness, settings, engine)
            if engine is not None
            else asyncio.to_thread(check_database_readiness, settings)
        )
        db_result, (ollama_status, model_available) = await asyncio.gather(
            db_coro,
            check_ollama_readiness(settings.generation),
        )
        openrouter_check = None
        gen_ready = ollama_status == "ready"
    mandatory_ready = (
        db_result.database_status == "ready"
        and db_result.pgvector_status == "ready"
        and db_result.migrations_status == "ready"
    )
    if not mandatory_ready:
        overall_status: Literal["ready", "degraded", "unavailable"] = "unavailable"
    elif gen_ready:
        overall_status = "ready"
    else:
        overall_status = "degraded"

    return ReadinessResponse(
        status=overall_status,
        version=__version__,
        dependencies=ReadinessDependencies(
            database=DatabaseCheck(status=db_result.database_status),
            pgvector=ExtensionCheck(
                status=db_result.pgvector_status,
                version=db_result.pgvector_version,
            ),
            migrations=MigrationCheck(
                status=db_result.migrations_status,
                current_revision=db_result.current_revision,
                expected_revision=db_result.expected_revision,
            ),
            ollama=OllamaCheck(
                status=ollama_status,
                model_configured=(
                    DEFAULT_OLLAMA_MODEL
                    if settings.generation.provider == "openrouter"
                    else settings.generation.model
                ),
                model_available=model_available,
            ),
            openrouter=openrouter_check,
        ),
    )


def get_readiness_probe(request: Request) -> ReadinessProbe:
    probe: ReadinessProbe | None = getattr(request.app.state, "readiness_probe", None)
    return probe if probe is not None else probe_readiness


@router.get("/live", response_model=LivenessResponse)
def liveness() -> LivenessResponse:
    """Report that the API process can serve requests, without probing dependencies."""
    return LivenessResponse(version=__version__)


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={
        200: {"model": ReadinessResponse, "description": "Mandatory dependencies are ready"},
        503: {
            "model": ReadinessResponse,
            "description": "One or more mandatory dependencies are unavailable",
        },
    },
)
async def readiness(
    request: Request,
    probe: Annotated[ReadinessProbe, Depends(get_readiness_probe)],
) -> JSONResponse:
    """Verify PostgreSQL, pgvector, Alembic migrations, and separate Ollama availability."""
    settings: Settings = request.app.state.catalog_settings
    shared_engine: Engine | None = getattr(request.app.state, "db_engine", None)
    if probe is probe_readiness:
        cache: ReadinessCache | None = getattr(request.app.state, "readiness_cache", None)
        if cache is None:
            cache = ReadinessCache()
            request.app.state.readiness_cache = cache

        async def _run_probe() -> ReadinessResponse:
            return (
                await probe_readiness(settings, engine=shared_engine)
                if shared_engine is not None
                else await probe_readiness(settings)
            )

        payload = await cache.get_or_refresh(_run_probe)
    else:
        payload = await probe(settings)
    mandatory_ready = (
        payload.dependencies.database.status == "ready"
        and payload.dependencies.pgvector.status == "ready"
        and payload.dependencies.migrations.status == "ready"
    )
    status_code = 200 if mandatory_ready else 503
    return JSONResponse(status_code=status_code, content=payload.model_dump())
