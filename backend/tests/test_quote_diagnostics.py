"""Synthetic source text only; no models, database or live requests."""

import json

import pytest
from embedding_support import make_chunks
from generation_support import SCOPE, FakeGenerator, retrieval, retriever, supported

from app.services.answers import AnswerService
from app.services.generation import diagnostics
from app.services.generation.errors import InvalidGeneration
from app.services.generation.models import GenerationConfig


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "source,quote,other,category,ambiguous",
    [
        (
            "Alpha runs.",
            "Beta waits.",
            "Beta waits.",
            "quote_found_in_another_selected_passage",
            False,
        ),
        ("Alpha  runs.", "Alpha runs.", "Other.", "whitespace_or_newline_difference", False),
        ("Alpha\nruns.", "Alpha runs.", "Other.", "whitespace_or_newline_difference", False),
        ("Alpha\nruns.", r"Alpha\nruns.", "Other.", "literal_json_escape_difference", False),
        (
            'Alpha says "go".',
            r"Alpha says \"go\".",
            "Other.",
            "literal_json_escape_difference",
            False,
        ),
        ("Café runs.", r"Caf\u00e9 runs.", "Other.", "literal_json_escape_difference", False),
        ("Alpha runs.", "Alpha runs!", "Other.", "unclassified_source_mismatch", False),
        ("Café runs.", "Cafe\u0301 runs.", "Other.", "unclassified_source_mismatch", False),
        ("Alpha runs.", "alpha runs.", "Other.", "unclassified_source_mismatch", False),
        ("Alpha  runs.", "Alpha runs.", "Alpha runs.", "unclassified_source_mismatch", True),
        ("Alpha runs.", "Invented guarantee.", "Other.", "unclassified_source_mismatch", False),
    ],
)
async def test_classification_never_accepts_mismatch_or_logs_text(
    source, quote, other, category, ambiguous, caplog
):
    chunks = [make_chunks(source)[0], make_chunks(other)[0]]
    value = supported()
    value["claims"][0]["quote"] = quote
    service = AnswerService(retriever(retrieval(chunks)), FakeGenerator(value), GenerationConfig())
    with pytest.raises(InvalidGeneration) as caught:
        await service.answer("q", SCOPE)
    assert type(caught.value.__cause__) is ValueError
    assert str(caught.value.__cause__) == (
        "Quote is not an exact substring of referenced evidence content"
    )
    diagnostics.log_generation_failure(caught.value)
    record = json.loads(caplog.records[-1].getMessage().split("diagnostic=", 1)[1])
    assert record["failure_stage"] == "answer_validation"
    metadata = record["quote_mismatch"]
    assert metadata["category"] == category
    assert metadata["ambiguous"] is ambiguous
    assert metadata["classification_failed"] is False
    assert all(
        type(v) is bool for k, v in metadata.items() if k not in {"category", "whitespace_subtype"}
    )
    assert all(text not in caplog.text for text in (source, quote, other))
    assert caplog.records[-1].exc_info is None


@pytest.mark.parametrize(
    "source,quote,subtype,leading,trailing",
    [
        ("A\r\nB", "A\nB", "crlf_to_lf", False, False),
        ("A\nB", "A\r\nB", "lf_to_crlf", False, False),
        ("A\tB", "A B", "tab_to_space", False, False),
        ("A B", "A\tB", "space_to_tab", False, False),
        ("A\nB", "A B", "newline_to_space", False, False),
        ("A  B", "A B", "repeated_whitespace", False, False),
        ("A B", "A   B", "repeated_whitespace", False, False),
        ("A\tB\nC", "A B C", "mixed", False, False),
        ("A\tB", " A B", "mixed", True, False),
        ("A B", " A B", "ambiguous", True, False),
        ("A B", "A B ", "ambiguous", False, True),
        ("A B", " A B ", "ambiguous", True, True),
        ("A\n B", "A B", "newline_removed", False, False),
        ("A\nB", "AB", None, False, False),
        ("A\u00a0B", "A B", "ambiguous", False, False),
        ("A\tB A\nB", "A B", "ambiguous", False, False),
        ("ab\tcd ab\tcd", "b c", "tab_to_space", False, False),
        ("A\tA\nA\tA", "A A A", "ambiguous", False, False),
    ],
)
def test_directional_metadata(source, quote, subtype, leading, trailing):
    assert quote not in source
    error = diagnostics.source_quote_error(quote, source, ())
    record = error.quote_mismatch.safe_record()
    if subtype is None:
        assert record["category"] == "unclassified_source_mismatch"
        assert "whitespace_subtype" not in record
    else:
        assert record["category"] == "whitespace_or_newline_difference"
        assert record["whitespace_subtype"] == subtype
        assert record["leading_whitespace_mismatch"] is leading
        assert record["trailing_whitespace_mismatch"] is trailing


@pytest.mark.anyio
@pytest.mark.parametrize(
    "separator", [" ", "\t", "\n", "\u00a0"], ids=["space", "tab", "lf", "nbsp"]
)
@pytest.mark.parametrize("source_count,quote_count", [(2, 1), (1, 3), (2, 2)])
async def test_repeated_separator_survives_prompt_and_response_json(
    separator, source_count, quote_count
):
    source = "First" + separator * source_count + "second"
    quote = "First" + separator * quote_count + "second"
    chunk = make_chunks(source)[0]
    value = supported()
    value["claims"][0]["quote"] = quote
    provider = FakeGenerator(value)
    service = AnswerService(retriever(retrieval([chunk])), provider, GenerationConfig())
    if source_count == quote_count:
        result = await service.answer("q", SCOPE)
        assert result.claims[0].text == result.claims[0].supports[0].quote == source
        (citation,) = result.citations
        assert (citation.evidence_id, citation.scope, citation.chunk) == ("E1", SCOPE, chunk)
    else:
        with pytest.raises(InvalidGeneration) as caught:
            await service.answer("q", SCOPE)
        error = caught.value.__cause__
        assert type(error) is ValueError
        assert error.quote_mismatch.safe_record() == {
            "category": "whitespace_or_newline_difference",
            "whitespace_subtype": "repeated_whitespace",
            "other_selected_passage_match": False,
            "json_escape_match": False,
            "whitespace_match": True,
            "ambiguous": False,
            "classification_failed": False,
            "leading_whitespace_mismatch": False,
            "trailing_whitespace_mismatch": False,
        }
    (request,) = provider.calls
    (item,) = json.loads(request.user)["evidence"]
    assert (item["id"], item["content"]) == ("E1", source)


@pytest.mark.anyio
async def test_exact_unicode_newline_quote_passes_without_diagnostic(caplog):
    source = 'Café says "go".\nThen waits.'
    chunk = make_chunks("Prefix.  " + source + "  Suffix.")[0]
    value = supported()
    value["claims"][0]["quote"] = source
    result = await AnswerService(
        retriever(retrieval([chunk])), FakeGenerator(value), GenerationConfig()
    ).answer("q", SCOPE)
    assert result.claims[0].text == source
    assert result.citations[0].chunk == chunk
    assert not caplog.records


def test_classifier_failure_preserves_rejection(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("PRIVATE DIAGNOSTIC FAILURE")

    monkeypatch.setattr(diagnostics.json, "dumps", broken)
    error = diagnostics.source_quote_error("wrong", "source", ())
    assert type(error) is ValueError
    assert str(error) == "Quote is not an exact substring of referenced evidence content"
    assert error.quote_mismatch.safe_record()["classification_failed"] is True
    assert error.quote_mismatch.safe_record()["category"] == "unclassified_source_mismatch"


def test_arbitrary_diagnostic_attribute_is_not_logged(caplog):
    error = ValueError("Quote is not an exact substring of referenced evidence content")
    error.quote_mismatch = {"category": "PRIVATE TEXT"}
    diagnostics.log_generation_failure(error)
    assert "PRIVATE TEXT" not in caplog.text
    assert "quote_mismatch" not in caplog.text
