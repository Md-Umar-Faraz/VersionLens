"""Allowlisted failure metadata only: never format exceptions or traceback locals."""

import json
import logging
import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum

from pydantic import ValidationError

from app.services.generation.models import is_valid_openrouter_model

logger = logging.getLogger(__name__)


_ALLOWED_FINISH_REASONS = frozenset(
    {"stop", "length", "tool_calls", "content_filter", "function_call", "error"}
)


@dataclass(frozen=True)
class ResponseEnvelopeMismatch:
    model: str | None = None
    choices_missing_or_empty: bool = False
    finish_reason: str = "missing"
    role_valid: bool = False
    tool_calls_present: bool = False
    content_empty: bool = True

    def safe_record(self) -> dict[str, str | bool | None]:
        safe_model = self.model if is_valid_openrouter_model(self.model) else None
        safe_reason = (
            self.finish_reason
            if self.finish_reason in _ALLOWED_FINISH_REASONS or self.finish_reason == "missing"
            else "other"
        )
        return {
            "model": safe_model,
            "choices_missing_or_empty": self.choices_missing_or_empty is True,
            "finish_reason": safe_reason,
            "role_valid": self.role_valid is True,
            "tool_calls_present": self.tool_calls_present is True,
            "content_empty": self.content_empty is True,
        }


def build_envelope_mismatch(
    *,
    model: object,
    choices_missing_or_empty: bool,
    finish_reason: object = None,
    role_valid: bool = False,
    tool_calls_present: bool = False,
    content_empty: bool = True,
) -> ResponseEnvelopeMismatch:
    """Build allowlisted envelope diagnostic metadata without retaining raw text."""
    safe_model = model if is_valid_openrouter_model(model) else None
    if finish_reason is None:
        safe_reason = "missing"
    elif isinstance(finish_reason, str) and finish_reason in _ALLOWED_FINISH_REASONS:
        safe_reason = finish_reason
    else:
        safe_reason = "other"
    return ResponseEnvelopeMismatch(
        model=safe_model,  # type: ignore[arg-type]
        choices_missing_or_empty=choices_missing_or_empty is True,
        finish_reason=safe_reason,
        role_valid=role_valid is True,
        tool_calls_present=tool_calls_present is True,
        content_empty=content_empty is True,
    )


@dataclass(frozen=True)
class ClaimQuoteMismatch:
    whitespace: bool = False
    casefold: bool = False
    punctuation: bool = False
    unicode_nfc: bool = False
    combined: bool = False
    claim_in_quote: bool = False
    quote_in_claim: bool = False
    literal_escape: bool = False
    classification_failed: bool = False
    input_limit_exceeded: bool = False

    def safe_record(self) -> dict[str, str | bool]:
        matches = [
            category
            for matched, category in (
                (self.whitespace, "whitespace_difference"),
                (self.casefold, "casefold_difference"),
                (self.punctuation, "punctuation_difference"),
                (self.unicode_nfc, "unicode_normalization_difference"),
                (self.claim_in_quote, "claim_contained_in_quote"),
                (self.quote_in_claim, "quote_contained_in_claim"),
                (self.literal_escape, "literal_json_escape_difference"),
            )
            if matched is True
        ]
        category = "unclassified_text_difference"
        if len(matches) == 1:
            category = matches[0]
        elif len(matches) > 1:
            category = "ambiguous_text_difference"
        elif self.combined is True:
            category = "combined_text_difference"
        return {
            "category": category,
            "whitespace_equivalent": self.whitespace is True,
            "casefold_equivalent": self.casefold is True,
            "punctuation_equivalent": self.punctuation is True,
            "unicode_nfc_equivalent": self.unicode_nfc is True,
            "combined_equivalent": self.combined is True,
            "claim_contained_in_quote": self.claim_in_quote is True,
            "quote_contained_in_claim": self.quote_in_claim is True,
            "literal_json_escape_equivalent": self.literal_escape is True,
            "ambiguous": len(matches) > 1,
            "classification_failed": self.classification_failed is True,
            "input_limit_exceeded": self.input_limit_exceeded is True,
        }


def _without_punctuation(text: str) -> str:
    return "".join(char for char in text if not unicodedata.category(char).startswith("P"))


def _combined_comparison(text: str) -> str:
    return " ".join(_without_punctuation(unicodedata.normalize("NFC", text).casefold()).split())


def _json_escape_matches(literal: str, decoded: str) -> bool:
    """Compare one complete layer of JSON string escaping on bounded inputs."""
    if "\\" not in literal:
        return False
    try:
        return bool(json.loads('"' + literal + '"') == decoded)
    except json.JSONDecodeError:
        return False


def claim_quote_error(claim: str, quote: str) -> ValueError:
    """Bounded equality probes for an already-rejected pair; retain no input text.

    Labels describe comparison results, never semantic equivalence or paraphrase.
    No transformed value is returned to the answer pipeline.
    """
    error = ValueError("Claim text does not exactly match its supporting quote")
    metadata = ClaimQuoteMismatch(classification_failed=True)
    try:
        if max(len(claim), len(quote)) > 4000:
            metadata = ClaimQuoteMismatch(input_limit_exceeded=True)
        else:
            metadata = ClaimQuoteMismatch(
                whitespace=" ".join(claim.split()) == " ".join(quote.split()),
                casefold=claim.casefold() == quote.casefold(),
                punctuation=_without_punctuation(claim) == _without_punctuation(quote),
                unicode_nfc=unicodedata.normalize("NFC", claim)
                == unicodedata.normalize("NFC", quote),
                combined=_combined_comparison(claim) == _combined_comparison(quote),
                claim_in_quote=0 < len(claim) < len(quote) and claim in quote,
                quote_in_claim=0 < len(quote) < len(claim) and quote in claim,
                literal_escape=_json_escape_matches(claim, quote)
                or _json_escape_matches(quote, claim),
            )
    except Exception:
        pass  # Preserve the existing rejection if classification itself fails.
    error.claim_quote_mismatch = metadata  # type: ignore[attr-defined]
    return error


class _WhitespaceSubtype(StrEnum):
    CRLF_TO_LF = "crlf_to_lf"
    LF_TO_CRLF = "lf_to_crlf"
    TAB_TO_SPACE = "tab_to_space"
    SPACE_TO_TAB = "space_to_tab"
    NEWLINE_TO_SPACE = "newline_to_space"
    NEWLINE_REMOVED = "newline_removed"
    REPEATED = "repeated_whitespace"
    MIXED = "mixed"
    AMBIGUOUS = "ambiguous"


def _run_change(source: str, generated: str) -> _WhitespaceSubtype:
    direct = {
        ("\r\n", "\n"): _WhitespaceSubtype.CRLF_TO_LF,
        ("\n", "\r\n"): _WhitespaceSubtype.LF_TO_CRLF,
        ("\t", " "): _WhitespaceSubtype.TAB_TO_SPACE,
        (" ", "\t"): _WhitespaceSubtype.SPACE_TO_TAB,
        ("\n", " "): _WhitespaceSubtype.NEWLINE_TO_SPACE,
        ("\r\n", " "): _WhitespaceSubtype.NEWLINE_TO_SPACE,
    }
    if change := direct.get((source, generated)):
        return change
    if source != generated and source.replace("\r", "").replace("\n", "") == generated:
        return _WhitespaceSubtype.NEWLINE_REMOVED
    if len(set(source + generated)) == 1:
        return _WhitespaceSubtype.REPEATED
    return _WhitespaceSubtype.AMBIGUOUS


@dataclass(frozen=True)
class _WhitespaceDetail:
    subtype: _WhitespaceSubtype
    leading: bool = False
    trailing: bool = False


def _whitespace_detail(quote: str, passage: str, needle: str, haystack: str) -> _WhitespaceDetail:
    # Map each folded character back to the passage. A separator maps to the
    # beginning of its run; the next word supplies the end-exclusive offset.
    offsets: list[int] = []
    for word in re.finditer(r"\S+", passage):
        if offsets:
            offsets.append(offsets[-1] + 1)
        offsets.extend(range(word.start(), word.end()))
    gaps = list(re.finditer(r"\s+", quote.strip()))
    separators = [i for i, char in enumerate(needle) if char == " "]
    prefix = quote[: len(quote) - len(quote.lstrip())]
    suffix = quote[len(quote.rstrip()) :]
    previous = None
    pos = haystack.find(needle)
    while pos >= 0:
        start = offsets[pos]
        end = offsets[pos + len(needle) - 1] + 1
        # An excerpt can start/end inside a run. Only count a boundary when
        # the generated prefix/suffix cannot be matched at this occurrence.
        leading = not passage.endswith(prefix, 0, start)
        trailing = not passage.startswith(suffix, end)
        changes = []
        for i, gap in zip(separators, gaps, strict=True):
            source = passage[offsets[pos + i] : offsets[pos + i + 1]]
            if source != gap[0]:
                changes.append((i, source, gap[0]))
        explanation = (leading, trailing, changes)
        if previous is not None and explanation != previous:
            return _WhitespaceDetail(_WhitespaceSubtype.AMBIGUOUS)
        previous = explanation
        pos = haystack.find(needle, pos + 1)  # Include overlapping occurrences.
    if previous is None:
        return _WhitespaceDetail(_WhitespaceSubtype.AMBIGUOUS)
    leading, trailing, changes = previous
    kinds = {_run_change(source, generated) for _, source, generated in changes}
    if not kinds or _WhitespaceSubtype.AMBIGUOUS in kinds:
        subtype = _WhitespaceSubtype.AMBIGUOUS
    elif len(kinds) > 1 or leading or trailing:
        subtype = _WhitespaceSubtype.MIXED
    else:
        subtype = kinds.pop()
    return _WhitespaceDetail(subtype, leading, trailing)


@dataclass(frozen=True)
class QuoteMismatch:
    other_passage: bool = False
    whitespace: bool = False
    json_escape: bool = False
    classification_failed: bool = False
    detail: _WhitespaceDetail | None = None

    def safe_record(self) -> dict[str, str | bool]:
        matches = [
            category
            for matched, category in (
                (self.other_passage, "quote_found_in_another_selected_passage"),
                (self.whitespace, "whitespace_or_newline_difference"),
                (self.json_escape, "literal_json_escape_difference"),
            )
            if matched is True
        ]
        record: dict[str, str | bool] = {
            "category": matches[0] if len(matches) == 1 else "unclassified_source_mismatch",
            "other_selected_passage_match": self.other_passage is True,
            "whitespace_match": self.whitespace is True,
            "json_escape_match": self.json_escape is True,
            "ambiguous": len(matches) > 1,
            "classification_failed": self.classification_failed is True,
        }
        if (
            type(self.detail) is _WhitespaceDetail
            and type(self.detail.subtype) is _WhitespaceSubtype
        ):
            record.update(
                whitespace_subtype=self.detail.subtype.value,
                leading_whitespace_mismatch=self.detail.leading is True,
                trailing_whitespace_mismatch=self.detail.trailing is True,
            )
        return record


def source_quote_error(quote: str, referenced: str, others: tuple[str, ...]) -> ValueError:
    """Annotate a rejection, never transform validation inputs or accept a quote.

    Comparisons use selected passages only. Whitespace folding and JSON string
    escaping are diagnostic probes, not evidence of the model's reasoning.
    Multiple matching probes remain unclassified rather than guessing a cause.
    """
    error = ValueError("Quote is not an exact substring of referenced evidence content")
    metadata = QuoteMismatch(classification_failed=True)
    try:
        folded = " ".join(quote.split())
        passage_folded = " ".join(referenced.split())
        whitespace = bool(folded) and folded in passage_folded
        metadata = QuoteMismatch(
            other_passage=any(quote in text for text in others),
            whitespace=whitespace,
            detail=_whitespace_detail(quote, referenced, folded, passage_folded)
            if whitespace
            else None,
            json_escape=any(
                quote in json.dumps(referenced, ensure_ascii=ascii_only)[1:-1]
                for ascii_only in (False, True)
            ),
        )
    except Exception:
        # Diagnostic failure must not replace the original validation rejection.
        pass
    error.quote_mismatch = metadata  # type: ignore[attr-defined]
    return error


_VALIDATION_TYPES = {
    "missing",
    "extra_forbidden",
    "literal_error",
    "string_type",
    "string_too_short",
    "string_too_long",
    "string_pattern_mismatch",
    "list_type",
    "too_short",
    "too_long",
    "model_type",
    "value_error",
}

_MESSAGES = {
    "Local generation provider failed": "provider_execution",
    "Ollama rejected the request": "provider_execution",
    "Ollama returned an unsupported response format": "response_envelope",
    "Ollama response exceeded the size limit": "response_envelope",
    "Ollama returned an invalid response": "response_envelope",
    "Ollama returned malformed model metadata": "model_metadata",
    "Ollama returned an invalid model identity": "model_metadata",
    "Ollama returned an incomplete or unexpected completion": "response_envelope",
    "Ollama returned invalid token usage or exceeded context": "response_envelope",
    "Ollama returned malformed response data": "provider_response_validation",
    "OpenRouter rejected the request": "provider_execution",
    "OpenRouter returned an unsupported response format": "response_envelope",
    "OpenRouter response exceeded the size limit": "response_envelope",
    "OpenRouter returned an invalid response": "response_envelope",
    "OpenRouter returned an unexpected model": "model_metadata",
    "OpenRouter returned an incomplete or unexpected completion": "response_envelope",
    "OpenRouter returned invalid token usage or exceeded context": "response_envelope",
    "OpenRouter returned malformed response data": "provider_response_validation",
    "Generated answer failed citation or schema validation": "answer_processing",
    "Unexpected model or oversized content": "answer_validation",
    "Unknown evidence ID": "answer_validation",
    "Quote is not an exact substring of referenced evidence content": "answer_validation",
    "Quote is not an exact substring of referenced passage": "answer_validation",
    "Claim text does not exactly match its supporting quote": "answer_validation",
    "Duplicate JSON key": "json_parsing",
    "Nonfinite JSON number": "json_parsing",
    "Answered results need claims; abstentions must have none": "schema_validation",
    "Abstentions must identify what cannot be answered": "schema_validation",
    "Unanswered aspects must be bounded nonempty text": "schema_validation",
    "Claims and supporting excerpts cannot be blank": "schema_validation",
    "Generated text contains binary controls": "schema_validation",
    "Citation labels belong in supports, not generated prose": "schema_validation",
}


def _safe_message(error: BaseException) -> str:
    # Do not call str(error): Pydantic and provider exceptions can contain input.
    if isinstance(error, UnicodeEncodeError):
        return "Invalid text encoding"
    if len(error.args) == 1 and type(error.args[0]) is str and error.args[0] in _MESSAGES:
        return error.args[0]
    return "Details omitted"


def log_generation_failure(error: BaseException) -> None:
    """Log a bounded explicit cause chain without changing request error handling."""
    try:
        chain: list[dict[str, object]] = []
        seen: set[int] = set()
        stage = "unclassified"
        quote_mismatch = None
        claim_quote_mismatch = None
        envelope_mismatch = None
        current: BaseException | None = error
        while current is not None and id(current) not in seen and len(chain) < 10:
            seen.add(id(current))
            name = type(current).__name__
            # Even dynamically supplied exception class names cannot inject log lines.
            name = (
                name if name.isascii() and name.isidentifier() and len(name) <= 80 else "Exception"
            )
            message = _safe_message(current)
            metadata = getattr(current, "quote_mismatch", None)
            if type(metadata) is QuoteMismatch:
                quote_mismatch = metadata.safe_record()
            claim_metadata = getattr(current, "claim_quote_mismatch", None)
            if type(claim_metadata) is ClaimQuoteMismatch:
                claim_quote_mismatch = claim_metadata.safe_record()
            env_metadata = getattr(current, "envelope_mismatch", None)
            if type(env_metadata) is ResponseEnvelopeMismatch:
                envelope_mismatch = env_metadata.safe_record()
            if message in _MESSAGES:
                stage = _MESSAGES[message]
            details = []
            if isinstance(current, ValidationError):
                stage = "schema_validation"
                for item in current.errors(include_input=False, include_url=False)[:12]:
                    cause = item.get("ctx", {}).get("error")
                    safe = (
                        _safe_message(cause)
                        if isinstance(cause, BaseException)
                        else "Details omitted"
                    )
                    # Never log Pydantic locations, messages, context or inputs verbatim.
                    code = item.get("type")
                    details.append(
                        {
                            "type": code if code in _VALIDATION_TYPES else "unclassified",
                            "safe_message": safe,
                        }
                    )
            elif isinstance(current, json.JSONDecodeError):
                stage = "json_parsing"
                message = "Invalid JSON"
            chain.append({"exception_type": name, "safe_message": message, "validation": details})
            current = current.__cause__
        record: dict[str, object] = {"failure_stage": stage, "chain": chain}
        if quote_mismatch is not None:
            record["quote_mismatch"] = quote_mismatch
        if claim_quote_mismatch is not None:
            record["claim_quote_mismatch"] = claim_quote_mismatch
        if envelope_mismatch is not None:
            record["response_envelope_mismatch"] = envelope_mismatch
        logger.error("generation_failed diagnostic=%s", json.dumps(record))
    except Exception:
        # A broken logging handler must not replace the existing HTTP error/cause.
        pass
