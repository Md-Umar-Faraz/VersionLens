"""Process liveness only; dependency readiness will be a separate endpoint."""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from app import __version__

router = APIRouter(prefix="/health", tags=["health"])


class LivenessResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: Literal["versionlens-api"] = "versionlens-api"
    version: str


@router.get("/live", response_model=LivenessResponse)
def liveness() -> LivenessResponse:
    """Report that the API process can serve requests, without probing dependencies."""
    return LivenessResponse(version=__version__)
