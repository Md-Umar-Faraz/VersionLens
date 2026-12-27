"""Evidence-only answer orchestration above the existing hybrid retrieval service."""

import asyncio
import json
import re
from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import ValidationError

from app.database.contracts import CorpusScope
from app.ingestion.chunk_models import DocumentChunk
from app.retrieval.evidence import Evidence, OmittedEvidence, select_evidence
from app.retrieval.models import HybridResult, validate_request
from app.services.generation.base import GenerationProvider
from app.services.generation.diagnostics import source_quote_error
from app.services.generation.errors import GenerationError, InvalidGeneration
from app.services.generation.models import (
    OPENROUTER_FREE_ROUTER_MODEL,
    Claim,
    GeneratedAnswer,
    GenerationConfig,
    GenerationMetadata,
    GenerationRequest,
    GenerationResult,
    Support,
    compact_json,
    is_valid_openrouter_model,
    strict_json,
)

PREMISE_INSTRUCTION = (
    " Version-premise verification: Check whether every asked feature, version number, and "
    "behavior actually appears in the cited evidence. Never cite older, partial, or different "
    "functionality to confirm an unstated or other-version premise; if absent or unsupported, "
    "return insufficient_evidence, claims=[], and explain why in unanswered."
)

RETRY_INSTRUCTION = (
    " RETRY FIX: Copy single complete sentences or intact blocks verbatim from one passage "
    "without dropping opening words, changing capitalization, or joining lines across code "
    "blocks. If no exact verbatim quote exists, omit that claim or return insufficient_evidence."
)

_RELEASE_ORIGIN_PATTERN = re.compile(
    r"\b(?:was|were|is|are|did|does|can)\b.*\b"
    r"(?:added in|introduced in|changed in|removed in|deprecated in|supported in|since|as of)\b",
    flags=re.IGNORECASE,
)


def _needs_premise_verification(question: str, version: str) -> bool:
    mentions = re.findall(r"\b(\d+\.\d+(?:\.\d+)?)\b", question)
    minor = ".".join(version.split(".")[:2])
    if any(token != version and token != minor for token in mentions):
        return True
    return bool(_RELEASE_ORIGIN_PATTERN.search(question))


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
    prompt_revision: str = "quote-first-v3"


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

    def _reserved_config(self, reserve_bytes: int) -> GenerationConfig:
        if reserve_bytes <= 0:
            return self.config
        limit = self.config.context_tokens - self.config.output_tokens - 1
        updated_reserve = min(limit, max(512, self.config.template_reserve + reserve_bytes))
        return self.config.model_copy(update={"template_reserve": updated_reserve})

    def _validate_response(
        self,
        generated: GenerationResult,
        evidence_items: tuple[Evidence, ...],
    ) -> tuple[GeneratedAnswer, tuple[Claim, ...], set[str]]:
        model_allowed = (
            is_valid_openrouter_model(generated.model)
            if self.config.provider == "openrouter"
            and self.config.model == OPENROUTER_FREE_ROUTER_MODEL
            else generated.model == self.config.model
        )
        if not model_allowed or len(generated.content.encode("utf-8")) > self.config.response_bytes:
            raise ValueError("Unexpected model or oversized content")
        parsed = GeneratedAnswer.model_validate(strict_json(generated.content))
        evidence = {item.evidence_id: item for item in evidence_items}
        used: set[str] = set()
        for claim in parsed.claims:
            for evidence_id in claim.evidence_ids:
                source = evidence.get(evidence_id)
                if source is None:
                    raise ValueError("Unknown evidence ID")
                if claim.quote not in source.hit.chunk.content:
                    raise source_quote_error(
                        claim.quote,
                        source.passage.text,
                        tuple(
                            item.passage.text
                            for item in evidence_items
                            if item.evidence_id != evidence_id
                        ),
                    )
                if claim.quote not in source.passage.text:
                    raise ValueError("Quote is not an exact substring of referenced passage")
                used.add(evidence_id)
        claims = tuple(
            Claim(
                text=item.quote,
                supports=[Support(evidence_id=ref, quote=item.quote) for ref in item.evidence_ids],
            )
            for item in parsed.claims
        )
        return parsed, claims, used

    def _retry_request(
        self,
        question: str,
        scope: CorpusScope,
        result: HybridResult,
        error: BaseException,
        use_premise: bool,
    ) -> tuple[GenerationRequest, tuple[Evidence, ...], tuple[OmittedEvidence, ...]] | None:
        mismatch = getattr(error, "quote_mismatch", None)
        if getattr(mismatch, "whitespace", False):
            note = (
                "Previous response rejected due to newline/whitespace mismatch across blocks "
                "or code lines. Copy single sentences or intact code blocks verbatim."
            )
        elif isinstance(error, ValueError) and str(error).startswith("Quote is not"):
            note = (
                "Previous response rejected because a quote altered capitalization or omitted "
                "opening words. Copy exact verbatim substrings from the exact source word."
            )
        else:
            note = (
                "Previous response rejected by strict schema or evidence ID validation. Return "
                "valid JSON with claims supported strictly by E# passage substrings."
            )
        extra_system = (PREMISE_INSTRUCTION if use_premise else "") + RETRY_INSTRUCTION
        feedback_bytes = len(note.encode("utf-8")) + 24
        reserve = len(extra_system.encode("utf-8")) + feedback_bytes
        if (
            self.config.template_reserve + reserve
            >= self.config.context_tokens - self.config.output_tokens
        ):
            return None
        selection = select_evidence(question, scope, result, self._reserved_config(reserve))
        if not selection.evidence:
            return None
        user_payload = json.loads(selection.request.user)
        user_payload["retry_note"] = note
        retry_req = GenerationRequest(
            selection.request.system + extra_system,
            compact_json(user_payload),
            selection.request.schema,
        )
        if retry_req.budget_units > self.config.input_budget:
            retry_req = GenerationRequest(
                selection.request.system + extra_system,
                selection.request.user,
                selection.request.schema,
            )
        return retry_req, selection.evidence, selection.omitted

    async def answer(self, question: str, scope: CorpusScope) -> AnswerResult:
        validate_request(question, 10)
        result = await asyncio.to_thread(self.retriever.search, question, scope, top_k=10)
        use_premise = self.config.premise_guard and _needs_premise_verification(
            question, scope.version
        )
        premise_bytes = len(PREMISE_INSTRUCTION.encode("utf-8")) if use_premise else 0
        selection = select_evidence(question, scope, result, self._reserved_config(premise_bytes))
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
        active_request = GenerationRequest(
            selection.request.system + PREMISE_INSTRUCTION
            if use_premise
            else selection.request.system,
            selection.request.user,
            selection.request.schema,
        )
        active_evidence = selection.evidence
        active_omitted = selection.omitted

        generated: GenerationResult | None = None
        parsed: GeneratedAnswer | None = None
        claims: tuple[Claim, ...] = ()
        used: set[str] = set()
        for attempt in range(1 + self.config.validation_retries):
            try:
                generated = await self.provider.generate(active_request)
            except GenerationError:
                raise
            except Exception as error:
                raise GenerationError("Local generation provider failed") from error
            try:
                parsed, claims, used = self._validate_response(generated, active_evidence)
                break
            except (
                ValueError,
                TypeError,
                ValidationError,
                RecursionError,
                json.JSONDecodeError,
            ) as error:
                if attempt >= self.config.validation_retries:
                    raise InvalidGeneration(
                        "Generated answer failed citation or schema validation"
                    ) from error
                retried = self._retry_request(question, scope, result, error, use_premise)
                if retried is None:
                    raise InvalidGeneration(
                        "Generated answer failed citation or schema validation"
                    ) from error
                active_request, active_evidence, active_omitted = retried
                selected_ids = tuple(e.hit.chunk.chunk_id for e in active_evidence)

        assert generated is not None and parsed is not None
        citations = tuple(
            Citation(e.evidence_id, scope, e.hit.chunk, e.hit.rank, e.hit.rrf_score)
            for e in active_evidence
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
                for claim in claims
            )
            if claims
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
            claims,
            citations,
            tuple(parsed.unanswered),
            "supported_claims" if claims else "model_abstained",
            selected_ids,
            active_omitted,
            metadata,
            active_request.budget_units,
        )
