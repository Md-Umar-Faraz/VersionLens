"""Discover exact published scopes without initializing answer dependencies."""

from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import Settings
from app.database.catalog import CorpusCatalog, PostgresCorpusCatalog
from app.database.connection import create_database_engine
from app.database.contracts import CorpusRevision, CorpusScope, StorageError

router = APIRouter(prefix="/corpora", tags=["corpora"])


def catalog_unavailable() -> HTTPException:
    return HTTPException(
        503,
        detail={"code": "catalog_unavailable", "message": "Ready corpus catalog is unavailable"},
    )


def get_corpus_catalog(request: Request) -> Iterator[CorpusCatalog]:
    shared_engine: Engine | None = getattr(request.app.state, "db_engine", None)
    if shared_engine is not None:
        yield PostgresCorpusCatalog(shared_engine)
        return
    settings: Settings = request.app.state.catalog_settings
    if settings.database_url is None:
        raise catalog_unavailable()
    # Fallback when requests run outside lifespan (e.g., isolated unit tests).
    try:
        engine = create_database_engine(settings)
    except (SQLAlchemyError, ValueError) as error:
        raise catalog_unavailable() from error
    try:
        yield PostgresCorpusCatalog(engine)
    finally:
        engine.dispose()


@router.get("", response_model=list[CorpusScope])
def list_corpora(
    catalog: Annotated[CorpusCatalog, Depends(get_corpus_catalog)],
) -> list[CorpusScope]:
    try:
        return catalog.list_ready()
    except StorageError as error:
        raise catalog_unavailable() from error


@router.get("/revisions", response_model=list[CorpusRevision])
def list_corpus_revisions(
    catalog: Annotated[CorpusCatalog, Depends(get_corpus_catalog)],
) -> list[CorpusRevision]:
    try:
        return catalog.list_revisions()
    except StorageError as error:
        raise catalog_unavailable() from error
