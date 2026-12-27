"""Offline passage extraction/selection tests; no services or models."""

import hashlib
import json
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime

import pytest
from generation_support import CHUNK, SCOPE, FakeGenerator, retrieval, retriever, supported

from app.ingestion import ChunkingConfig, DocumentChunker, DocumentMetadata
from app.ingestion.models import Documentation, DocumentBlock
from app.ingestion.parsers import parse_html
from app.retrieval.evidence import Evidence, build_prompt, select_evidence
from app.retrieval.models import RetrievalError
from app.retrieval.passages import Passage, extract_passages, overlaps, source_spans
from app.services.answers import AnswerService
from app.services.generation.diagnostics import log_generation_failure
from app.services.generation.errors import InvalidGeneration
from app.services.generation.models import GenerationConfig


def document(parts, title="Tasks", path="tasks"):
    url = f"https://docs.example/{path}"
    blocks = (DocumentBlock("heading", title, url, level=1),) + tuple(
        DocumentBlock(kind, text, url) for kind, text in parts
    )
    doc = Documentation(
        url,
        url,
        title,
        "text/html",
        hashlib.sha256(repr(blocks).encode()).hexdigest(),
        datetime(2026, 1, 1, tzinfo=UTC),
        blocks,
    )
    return DocumentChunker(ChunkingConfig(max_chars=10000, overlap_chars=0)).chunk(
        doc, DocumentMetadata(library_name=SCOPE.library_name, version=SCOPE.version)
    )[0]


def test_exact_offsets_complete_adjacent_paragraphs_and_immutable_parent():
    first, second = "First paragraph.\n  Keep spaces.", "Second paragraph: Case!"
    chunk = document([("text", first), ("text", second)])
    hit = retrieval([chunk]).hits[0]
    candidates = extract_passages(hit, SCOPE)
    pair = next(p for p in candidates if p.text == first + "\n\n" + second)
    assert pair.text == chunk.content[pair.start_char : pair.end_char]
    assert pair.start_char == len("Tasks\n\n") and pair.end_char == len(chunk.content)
    assert source_spans(pair) == ((1, 0, len(first)), (2, 0, len(second)))
    assert pair.hit is hit and pair.hit.chunk is chunk and pair.scope == SCOPE
    with pytest.raises(FrozenInstanceError):
        pair.text = "changed"
    assert chunk.content_hash == hashlib.sha256(chunk.content.encode()).hexdigest()


@pytest.mark.parametrize(
    "change",
    [
        {"text": "rewritten"},
        {"start_char": -1},
        {"end_char": 99999},
        {"start_char": True},
        {"end_char": 0},
    ],
)
def test_invalid_slice_rejected(change):
    chunk = document([("text", "An exact paragraph.")])
    passage = extract_passages(retrieval([chunk]).hits[0], SCOPE)[0]
    with pytest.raises(RetrievalError):
        replace(passage, **change)


def test_wrong_scope_and_cross_scope_prompt_rejected():
    chunk = document([("text", "An exact paragraph.")])
    p = extract_passages(retrieval([chunk]).hits[0], SCOPE)[0]
    with pytest.raises(RetrievalError):
        replace(p, scope=type(SCOPE)(**(SCOPE.model_dump() | {"version": "other"})))
    other = type(SCOPE)(**(SCOPE.model_dump() | {"corpus_id": "corpus_" + "f" * 64}))
    with pytest.raises(RetrievalError):
        build_prompt("q", other, [Evidence("E1", p)])


def test_code_is_indivisible_and_nonadjacent_text_is_never_joined():
    code = "if ready:\n    run()\n\n    wait()\n"
    chunk = document([("text", "Before."), ("code", code), ("text", "After.")])
    candidates = extract_passages(retrieval([chunk]).hits[0], SCOPE)
    assert any(p.text == code for p in candidates)
    assert all(p.text in chunk.content for p in candidates)
    assert all("Before.\n\nAfter." != p.text for p in candidates)
    for p in candidates:
        if "run()" in p.text:
            assert code in p.text
    p = next(p for p in candidates if p.text == code)
    with pytest.raises(RetrievalError, match="code blocks"):
        replace(p, end_char=p.end_char - 1, text=p.text[:-1])


def test_overlap_and_identical_passages_are_not_double_selected():
    text = "Task execution awaits a Future."
    chunk = document([("text", text)])
    # Different parent chunk identities, overlapping ranges from the same source.
    other = replace(chunk, chunk_id="chunk_" + "b" * 64, chunk_index=1)
    a = extract_passages(retrieval([chunk]).hits[0], SCOPE)[-1]
    b = extract_passages(retrieval([other]).hits[0], SCOPE)[-1]
    assert overlaps(a, b)
    selected = select_evidence(
        "Task execution", SCOPE, retrieval([chunk, other]), GenerationConfig()
    )
    assert len(selected.evidence) == 1
    assert selected.omitted[0].reason == "passage_overlap"
    same = document([("text", text)], path="another")
    p = next(p for p in extract_passages(retrieval([same]).hits[0], SCOPE) if p.text == text)
    q = next(p for p in extract_passages(retrieval([chunk]).hits[0], SCOPE) if p.text == text)
    assert overlaps(p, q)


def test_partial_source_overlap_detected_and_adjacent_ranges_allowed():
    chunk = document([("text", "abcdef")])
    hit = retrieval([chunk]).hits[0]
    start = chunk.content.index("abcdef")
    a = Passage(hit, SCOPE, start, start + 4, "abcd")
    b = Passage(hit, SCOPE, start + 3, start + 6, "def")
    c = Passage(hit, SCOPE, start + 4, start + 6, "ef")
    assert overlaps(a, b) and not overlaps(a, c)


def test_complementary_passages_fit_deterministically_without_mutating_chunks():
    scheduling = "create_task wraps a coroutine into a Task, automatically scheduled to run soon."
    execution = "Task execution suspends on a Future and resumes when it completes."
    chunks = [
        document(
            [("text", scheduling), ("text", "Unrelated details. " * 100)],
            "Creating tasks",
            "create",
        ),
        document(
            [("text", execution), ("text", "Unrelated details. " * 100)], "Task execution", "task"
        ),
    ]
    result = retrieval(chunks)
    query = "How does create_task schedule a coroutine and manage Task execution?"
    first = select_evidence(query, SCOPE, result, GenerationConfig())
    assert first == select_evidence(query, SCOPE, result, GenerationConfig())
    assert len(first.evidence) == 2
    assert {e.passage.text for e in first.evidence} == {scheduling, execution}
    assert first.request.budget_units <= 2816
    assert first.request.budget_units == (
        len(first.request.system.encode())
        + len(first.request.user.encode())
        + len(json.dumps(first.request.schema, ensure_ascii=False, separators=(",", ":")).encode())
    )
    assert [e.evidence_id for e in first.evidence] == ["E1", "E2"]
    for e in first.evidence:
        assert e.hit is result.hits[e.hit.rank - 1]
        assert e.passage.text == e.hit.chunk.content[e.passage.start_char : e.passage.end_char]
    assert result.hits[0].chunk is chunks[0] and result.hits[1].chunk is chunks[1]


def test_exact_budget_boundary_and_explicit_omission():
    chunk = CHUNK
    initial = select_evidence("q", SCOPE, retrieval([chunk]), GenerationConfig())
    question = "q" + "x" * (2816 - initial.request.budget_units)
    exact = select_evidence(question, SCOPE, retrieval([chunk]), GenerationConfig())
    assert exact.request.budget_units == 2816 and len(exact.evidence) == 1
    too_large = select_evidence(question + "x", SCOPE, retrieval([chunk]), GenerationConfig())
    assert not too_large.evidence and too_large.omitted[0].reason == "context_budget"


def test_overlap_only_prose_does_not_become_a_standalone_candidate():
    chunk = document([("text", "Old overlap."), ("text", "New paragraph.")])
    parts = list(chunk.parts)
    parts[1] = replace(parts[1], is_overlap=True)
    chunk = replace(chunk, parts=tuple(parts))
    candidates = extract_passages(retrieval([chunk]).hits[0], SCOPE)
    assert not any(p.text == "Old overlap." for p in candidates)
    assert any(p.text == "New paragraph." for p in candidates)


def test_passage_sources_with_invalid_offsets_are_rejected():
    chunk = document([("text", "Exact content.")])
    bad = replace(chunk.parts[1], end_char=999)
    chunk = replace(chunk, parts=(chunk.parts[0], bad))
    with pytest.raises(RetrievalError, match="provenance"):
        select_evidence("content", SCOPE, retrieval([chunk]), GenerationConfig())


@pytest.mark.anyio
@pytest.mark.parametrize("quote_inside", [True, False])
async def test_parent_quote_outside_passage_fails_and_citations_keep_original(quote_inside, caplog):
    excerpt = "create_task schedules a coroutine."
    hidden = "Private unrelated detail. " * 100
    chunk = document([("text", excerpt), ("text", hidden)])
    value = supported()
    value["claims"][0]["quote"] = excerpt if quote_inside else "Private unrelated detail."
    service = AnswerService(retriever(retrieval([chunk])), FakeGenerator(value), GenerationConfig())
    if quote_inside:
        result = await service.answer("create_task coroutine", SCOPE)
        assert result.citations[0].chunk is chunk
        assert result.citations[0].scope == SCOPE and result.citations[0].evidence_id == "E1"
    else:
        with pytest.raises(InvalidGeneration) as caught:
            await service.answer("create_task coroutine", SCOPE)
        assert (
            str(caught.value.__cause__) == "Quote is not an exact substring of referenced passage"
        )
        log_generation_failure(caught.value)
        assert '"failure_stage": "answer_validation"' in caplog.text
        assert "Private" not in caplog.text


@pytest.mark.anyio
@pytest.mark.parametrize(("html_break", "line_break"), [("<br>", "\n"), ("\r\n", "\r\n")])
@pytest.mark.parametrize("flattened", [False, True])
async def test_multiline_quote_survives_parser_prompt_and_answer(html_break, line_break, flattened):
    _, (block,) = parse_html(f"<pre>begin{html_break}end</pre>", "https://docs.example/tasks")
    chunk = document([(block.kind, block.text)])
    excerpt = "begin" + line_break + "end"
    assert excerpt == block.text
    value = supported()
    value["claims"][0]["quote"] = "begin end" if flattened else excerpt
    provider = FakeGenerator(value)
    service = AnswerService(retriever(retrieval([chunk])), provider, GenerationConfig())
    if flattened:
        with pytest.raises(InvalidGeneration) as caught:
            await service.answer("q", SCOPE)
        error = caught.value.__cause__
        assert type(error) is ValueError
        assert str(error) == "Quote is not an exact substring of referenced evidence content"
        assert error.quote_mismatch.safe_record()["whitespace_subtype"] == "newline_to_space"
    else:
        result = await service.answer("q", SCOPE)
        (claim,) = result.claims
        (support,) = claim.supports
        (citation,) = result.citations
        assert claim.text == support.quote == excerpt
        assert support.evidence_id == citation.evidence_id == "E1"
        assert citation.chunk is chunk
    (request,) = provider.calls
    (item,) = json.loads(request.user)["evidence"]
    assert item["id"] == "E1" and excerpt in item["content"]
    assert json.dumps(excerpt)[1:-1] in request.user


@pytest.fixture
def anyio_backend():
    return "asyncio"
