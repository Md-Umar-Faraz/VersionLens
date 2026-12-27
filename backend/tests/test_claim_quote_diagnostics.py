"""Classify synthetic model strings without accepting or logging mismatches."""

import json

import pytest
from generation_support import SCOPE, FakeGenerator, retriever

from app.services.answers import AnswerService
from app.services.generation import diagnostics
from app.services.generation.models import GenerationConfig


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.parametrize(
    "quote,claim,category",
    [
        ("Private  task waits.", "Private task waits.", "whitespace_difference"),
        ("Private task\nwaits.", "Private task\r\nwaits.", "whitespace_difference"),
        ("Private task waits.", " Private task waits. ", "ambiguous_text_difference"),
        ("Private task\twaits.", "Private task waits.", "whitespace_difference"),
        ("Private task waits.", "private task waits.", "casefold_difference"),
        ("Private task waits.", "Private task waits!", "punctuation_difference"),
        (
            "Private caf\u00e9 waits.",
            "Private cafe\u0301 waits.",
            "unicode_normalization_difference",
        ),
        ("Private  task waits.", "private task waits!", "combined_text_difference"),
        ("Private task waits.", "Private task does not wait.", "unclassified_text_difference"),
        ("Private task waits.", "Private task pauses.", "unclassified_text_difference"),
        ("Private task waits.", "Private callback waits.", "unclassified_text_difference"),
        ("Private \u212a waits.", "Private K waits.", "ambiguous_text_difference"),
        ("Private task waits.", "task waits", "claim_contained_in_quote"),
        ("task waits", "Private task waits.", "quote_contained_in_claim"),
        ("Private task\nwaits.", r"Private task\nwaits.", "literal_json_escape_difference"),
        (r"Private task\twaits.", "Private task\twaits.", "literal_json_escape_difference"),
        ("Private café.", r"Private caf\u00E9.", "literal_json_escape_difference"),
        ('Private "task".', r"Private \"task\".", "ambiguous_text_difference"),
        (r"Private \q\nwaits.", "Private \\q\nwaits.", "unclassified_text_difference"),
        ("Private task\nwaits.", r"Private task\\nwaits.", "unclassified_text_difference"),
    ],
)
def test_legacy_mismatch_metadata_is_redacted(quote, claim, category, caplog):
    error = diagnostics.claim_quote_error(claim, quote)
    diagnostics.log_generation_failure(error)
    record = json.loads(caplog.records[-1].getMessage().split("diagnostic=", 1)[1])
    assert record["failure_stage"] == "answer_validation"
    assert "quote_mismatch" not in record
    metadata = record["claim_quote_mismatch"]
    assert metadata["category"] == category
    assert metadata["claim_contained_in_quote"] is (claim in quote)
    assert metadata["quote_contained_in_claim"] is (quote in claim)
    assert metadata["literal_json_escape_equivalent"] is (
        category == "literal_json_escape_difference" or claim == r"Private \"task\"."
    )
    assert metadata["ambiguous"] is (category == "ambiguous_text_difference")
    assert metadata["classification_failed"] is False
    assert metadata["input_limit_exceeded"] is False
    assert all(type(v) is bool for k, v in metadata.items() if k != "category")
    assert all(text not in caplog.text for text in (quote, claim, "PRIVATE QUESTION"))
    assert caplog.records[-1].exc_info is None
    assert vars(error) == {"claim_quote_mismatch": error.claim_quote_mismatch}
    assert all(type(v) is bool for v in vars(error.claim_quote_mismatch).values())


@pytest.mark.anyio
async def test_derived_claim_keeps_provenance():
    result = await AnswerService(retriever(), FakeGenerator(), GenerationConfig()).answer(
        "q", SCOPE
    )
    assert result.claims[0].text == result.claims[0].supports[0].quote
    assert result.citations[0].scope == SCOPE
    assert result.citations[0].evidence_id == "E1"


def test_classifier_failure_and_bound_preserve_fixed_rejection(monkeypatch):
    def broken(*args):
        raise RuntimeError("PRIVATE failure")

    monkeypatch.setattr(diagnostics, "_without_punctuation", broken)
    error = diagnostics.claim_quote_error("Private claim", "Private quote")
    assert type(error) is ValueError
    assert str(error) == "Claim text does not exactly match its supporting quote"
    assert error.claim_quote_mismatch.safe_record()["classification_failed"] is True
    oversized = diagnostics.claim_quote_error("x" * 4001, "y")
    assert oversized.claim_quote_mismatch.safe_record()["input_limit_exceeded"] is True
    assert oversized.claim_quote_mismatch.safe_record()["classification_failed"] is False


def test_arbitrary_attribute_cannot_be_logged(caplog):
    error = ValueError("Claim text does not exactly match its supporting quote")
    error.claim_quote_mismatch = {"category": "PRIVATE"}
    diagnostics.log_generation_failure(error)
    assert "PRIVATE" not in caplog.text
    assert "claim_quote_mismatch" not in caplog.text


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("size", [4000, 4001])
def test_new_probes_respect_either_input_limit(size, swap):
    # The extra backslash makes both containment and one-layer escaping match.
    decoded = "\\" + "x" * (size - 2)
    literal = "\\" + decoded
    claim, quote = (literal, decoded) if swap else (decoded, literal)
    metadata = diagnostics.claim_quote_error(claim, quote).claim_quote_mismatch.safe_record()
    within_limit = size == 4000
    assert metadata["input_limit_exceeded"] is (not within_limit)
    assert metadata["claim_contained_in_quote"] is (within_limit and not swap)
    assert metadata["quote_contained_in_claim"] is (within_limit and swap)
    assert metadata["literal_json_escape_equivalent"] is within_limit
    assert metadata["ambiguous"] is within_limit
