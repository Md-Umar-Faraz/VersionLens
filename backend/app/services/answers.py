"""Evidence-only answer orchestration above the existing hybrid retrieval service."""

import asyncio
from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import ValidationError

from app.database.contracts import CorpusScope
from app.ingestion.chunk_models import DocumentChunk
from app.retrieval.evidence import OmittedEvidence, select_evidence
from app.retrieval.models import HybridResult, validate_request
from app.services.generation.base import GenerationProvider
from app.services.generation.errors import GenerationError, InvalidGeneration
from app.services.generation.models import (
    Claim,
    GeneratedAnswer,
    GenerationConfig,
    GenerationMetadata,
    strict_json,
)


class HybridRetriever(Protocol):
    def search(self, query: str, scope: CorpusScope, *, top_k: int = 5) -> HybridResult: ...


@dataclass(frozen=True)
class Citation:
    evidence_id: str
    scope: CorpusScope
    chunk: DocumentChunk
    retrieval_rank: int
    rrf_score: float


@dataclass(frozen=True)
class AnswerResult:
    status: Literal["answered", "insufficient_evidence"]
    scope: CorpusScope
    answer: str
    claims: tuple[Claim, ...]
    citations: tuple[Citation, ...]
    unanswered: tuple[str, ...]
    reason: Literal["supported_claims", "no_matches", "context_budget", "model_abstained"]
    selected_chunk_ids: tuple[str, ...]
    omitted: tuple[OmittedEvidence, ...]
    generation: GenerationMetadata | None
    prompt_budget_units: int
    prompt_revision: str = "evidence-only-v1"


class AnswerService:
    def __init__(
        self,
        retriever: HybridRetriever,
        provider: GenerationProvider,
        config: GenerationConfig,
    ):
        self.retriever = retriever
        self.provider = provider
        self.config = config

    async def answer(self, question: str, scope: CorpusScope) -> AnswerResult:
        validate_request(question, 10)
        result = await asyncio.to_thread(self.retriever.search, question, scope, top_k=10)
        selection = select_evidence(question, scope, result, self.config)
        selected_ids = tuple(e.hit.chunk.chunk_id for e in selection.evidence)
        if not selection.evidence:
            return AnswerResult(
                "insufficient_evidence",
                scope,
                "Insufficient documentation evidence.",
                (),
                (),
                (question,),
                "context_budget" if result.hits else "no_matches",
                (),
                selection.omitted,
                None,
                selection.request.budget_units,
            )
        try:
            generated = await self.provider.generate(selection.request)
        except GenerationError:
            raise
        except Exception as error:
            raise GenerationError("Local generation provider failed") from error
        try:
            if (
                generated.model != self.config.model
                or len(generated.content.encode("utf-8")) > self.config.response_bytes
            ):
                raise ValueError("Unexpected model or oversized content")
            parsed = GeneratedAnswer.model_validate(strict_json(generated.content))
            evidence = {item.evidence_id: item for item in selection.evidence}
            used: set[str] = set()
            for claim in parsed.claims:
                for support in claim.supports:
                    source = evidence.get(support.evidence_id)
                    if source is None or support.quote not in source.hit.chunk.content:
                        raise ValueError("Unknown evidence reference or fabricated excerpt")
                    used.add(support.evidence_id)
        except (ValueError, TypeError, ValidationError, RecursionError) as error:
            raise InvalidGeneration(
                "Generated answer failed citation or schema validation"
            ) from error
        citations = tuple(
            Citation(e.evidence_id, scope, e.hit.chunk, e.hit.rank, e.hit.rrf_score)
            for e in selection.evidence
            if e.evidence_id in used
        )
        answer = (
            "\n\n".join(
                claim.text
                + " "
                + " ".join(
                    f"[{ref}]"
                    for ref in dict.fromkeys(support.evidence_id for support in claim.supports)
                )
                for claim in parsed.claims
            )
            if parsed.claims
            else "Insufficient documentation evidence."
        )
        # Do not expose the raw model payload: only validated claims are published.
        metadata = GenerationMetadata(
            generated.model,
            generated.model_digest,
            generated.prompt_tokens,
            generated.output_tokens,
        )
        return AnswerResult(
            parsed.status,
            scope,
            answer,
            tuple(parsed.claims),
            citations,
            tuple(parsed.unanswered),
            "supported_claims" if parsed.claims else "model_abstained",
            selected_ids,
            selection.omitted,
            metadata,
            selection.request.budget_units,
        )
