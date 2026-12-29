"""Non-streaming, explicitly scoped answers with server-owned citation metadata."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.api.dependencies import AnswerRuntime, get_answer_runtime
from app.api.security import require_answer_access
from app.database.contracts import CorpusNotFound, CorpusScope
from app.retrieval.models import RetrievalError, validate_request
from app.services.answers import AnswerResult
from app.services.embeddings.errors import InputTooLong, ModelUnavailable
from app.services.generation.diagnostics import log_generation_failure
from app.services.generation.errors import (
    GenerationError,
    GenerationTimeout,
    GenerationUnavailable,
)

router = APIRouter(prefix="/answers", tags=["answers"])


class AnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(min_length=1, max_length=4000)
    scope: CorpusScope

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        validate_request(value, 10)
        return value


@router.post(
    "",
    response_model=AnswerResult,
    dependencies=[Depends(require_answer_access)],
)
async def answer(
    request: AnswerRequest,
    runtime: Annotated[AnswerRuntime, Depends(get_answer_runtime)],
) -> AnswerResult:
    try:
        return await runtime.answer(request.question, request.scope)
    except GenerationTimeout as error:
        raise HTTPException(
            504, detail={"code": "generation_timeout", "message": str(error)}
        ) from error
    except GenerationUnavailable as error:
        raise HTTPException(
            503, detail={"code": "generation_unavailable", "message": str(error)}
        ) from error
    except RetrievalError as error:
        # HybridSearch intentionally wraps branch errors. Preserve its contract
        # while distinguishing known actionable causes at the HTTP boundary.
        cause: BaseException | None = error.__cause__
        for _ in range(10):
            if isinstance(cause, InputTooLong):
                raise HTTPException(
                    422,
                    detail={
                        "code": "query_too_long",
                        "message": "Question exceeds the configured embedding profile token limit",
                    },
                ) from error
            if isinstance(cause, ModelUnavailable):
                raise HTTPException(
                    503,
                    detail={
                        "code": "embedding_unavailable",
                        "message": "Pinned local embedding runtime or model assets are unavailable",
                    },
                ) from error
            if isinstance(cause, CorpusNotFound):
                raise HTTPException(
                    404,
                    detail={
                        "code": "corpus_not_found",
                        "message": "No ready corpus matches the exact scope",
                    },
                ) from error
            if cause is None:
                break
            cause = cause.__cause__
        raise HTTPException(
            503,
            detail={
                "code": "retrieval_failed",
                "message": "Scoped retrieval failed; no answer generated",
            },
        ) from error
    except GenerationError as error:
        log_generation_failure(error)
        raise HTTPException(
            502,
            detail={
                "code": "generation_failed",
                "message": "Answer generation failed validation or execution",
            },
        ) from error
    except ValueError as error:
        raise HTTPException(
            422,
            detail={
                "code": "invalid_answer_request",
                "message": "Question, scope or prompt budget is invalid",
            },
        ) from error
