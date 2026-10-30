import hashlib
import random
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from app.ingestion import ChunkingConfig, DocumentChunker, DocumentMetadata
from app.ingestion.errors import DocumentTooLarge, MalformedDocument
from app.ingestion.models import Documentation, DocumentBlock
from app.ingestion.parsers import parse_html, parse_markdown

URL = "https://docs.example/1.0/guide"
META = DocumentMetadata(library_name="example", version="1.0.0")


def document(*blocks):
    raw = "\n".join(b.text for b in blocks)
    return Documentation(
        URL,
        URL,
        "Guide",
        "text/html",
        hashlib.sha256(raw.encode()).hexdigest(),
        datetime(2026, 1, 1, tzinfo=UTC),
        tuple(blocks),
    )


def text(value):
    return DocumentBlock("text", value, URL)


def heading(value, level=1, anchor="section"):
    return DocumentBlock("heading", value, URL + "#" + anchor, level=level)


def code(value):
    return DocumentBlock("code", value, URL, language="python")


def chunker(size=96, overlap=0, **kwargs):
    return DocumentChunker(ChunkingConfig(max_chars=size, overlap_chars=overlap, **kwargs))


def assert_invariants(doc, chunks, config):
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert len({c.document_id for c in chunks}) <= 1
    reconstructed = {i: [] for i, b in enumerate(doc.blocks) if b.text.strip()}
    ends = {i: 0 for i in reconstructed}
    for index, chunk in enumerate(chunks):
        assert len(chunk.content) <= config.max_chars
        assert chunk.content == "\n\n".join(part.text for part in chunk.parts)
        assert chunk.content_hash == hashlib.sha256(chunk.content.encode()).hexdigest()
        assert (chunk.library_name, chunk.version) == (META.library_name, META.version)
        assert chunk.source_url.split("#")[0] == doc.source_url
        assert any(not part.is_overlap for part in chunk.parts)
        overlap_parts = [part for part in chunk.parts if part.is_overlap]
        assert len("\n\n".join(p.text for p in overlap_parts)) <= config.overlap_chars
        for part in chunk.parts:
            original = doc.blocks[part.block_index]
            assert original.text[part.start_char : part.end_char] == part.text
            assert part.source_url == original.source_url
            assert part.kind == original.kind
            if part.is_overlap:
                assert part.kind == "text" and index > 0
                assert chunk.heading_path == chunks[index - 1].heading_path
                assert any(
                    p.block_index == part.block_index
                    and not p.is_overlap
                    and p.start_char <= part.start_char
                    and p.end_char >= part.end_char
                    for p in chunks[index - 1].parts
                )
            else:
                assert part.start_char == ends[part.block_index]
                ends[part.block_index] = part.end_char
                reconstructed[part.block_index].append(part.text)
    for index, pieces in reconstructed.items():
        assert "".join(pieces) == doc.blocks[index].text


def test_normal_section_metadata_and_code():
    doc = document(heading("Introduction"), text("Use the client."), code("client.run()\n"))
    chunks = DocumentChunker().chunk(doc, META)
    assert len(chunks) == 1
    assert chunks[0].heading_path == ("Introduction",)
    assert chunks[0].source_url == URL + "#section"
    assert chunks[0].parts[-1].language == "python"
    assert_invariants(doc, chunks, ChunkingConfig())


def test_heading_hierarchy_siblings_skipped_levels_and_preamble():
    doc = document(
        text("Preamble"),
        heading("Root"),
        text("Introduction"),
        heading("Deep", 3),
        text("Deep content"),
        heading("Sibling", 2),
        text("Sibling content"),
        heading("New root", 1),
        text("Other content"),
    )
    chunks = DocumentChunker().chunk(doc, META)
    assert [c.heading_path for c in chunks] == [
        (),
        ("Root",),
        ("Root", "Deep"),
        ("Root", "Sibling"),
        ("New root",),
    ]
    assert not any(p.is_overlap for c in chunks for p in c.parts)
    assert_invariants(doc, chunks, ChunkingConfig())


def test_headings_only_and_repeated_headings_are_not_lost():
    doc = document(heading("Same"), heading("Same"), heading("Child", 2))
    chunks = DocumentChunker().chunk(doc, META)
    assert len(chunks) == 3
    assert chunks[0].content_hash == chunks[1].content_hash
    assert chunks[0].chunk_id != chunks[1].chunk_id
    assert_invariants(doc, chunks, ChunkingConfig())


def test_fitting_code_stays_whole_even_when_previous_content_fills_chunk():
    doc = document(text("a" * 50), code("print('hello world')\n" * 2))
    engine = chunker(64, 16)
    chunks = engine.chunk(doc, META)
    parts = [p for c in chunks for p in c.parts if p.kind == "code"]
    assert len(parts) == 1 and parts[0].text == doc.blocks[1].text
    assert not parts[0].is_overlap
    assert_invariants(doc, chunks, engine.config)


def test_oversized_code_splits_only_at_lines_when_lines_fit():
    doc = document(heading("Example"), code("    run()\n" * 30))
    engine = chunker(64, 16)
    chunks = engine.chunk(doc, META)
    parts = [p for c in chunks for p in c.parts if p.kind == "code"]
    assert len(parts) > 1
    assert all(p.text.endswith("\n") and p.language == "python" for p in parts)
    assert_invariants(doc, chunks, engine.config)


@pytest.mark.parametrize("block", [text("x" * 401), code("x" * 401), heading("x" * 401)])
def test_unbreakable_oversized_content_has_hard_bound_without_data_loss(block):
    doc = document(block)
    engine = chunker(64, 16)
    chunks = engine.chunk(doc, META)
    assert len(chunks) > 1
    assert_invariants(doc, chunks, engine.config)


def test_paragraph_boundaries_are_preferred():
    paragraph = "One meaningful paragraph.\n\n"
    doc = document(text(paragraph * 8))
    chunks = chunker(64).chunk(doc, META)
    assert all(p.text.endswith("\n\n") for c in chunks for p in c.parts)
    assert_invariants(doc, chunks, chunker(64).config)


def test_controlled_overlap_within_long_prose():
    doc = document(heading("Heading"), text("Several words in a long explanation. " * 30))
    engine = chunker(96, 24)
    chunks = engine.chunk(doc, META)
    assert any(p.is_overlap for c in chunks for p in c.parts)
    assert_invariants(doc, chunks, engine.config)


def test_no_overlap_across_sections_or_after_code():
    doc = document(
        heading("A"),
        text("words " * 9),
        code("print(1)\n" * 7),
        text("explanation " * 10),
        heading("B"),
        text("new section " * 10),
    )
    engine = chunker(80, 30)
    chunks = engine.chunk(doc, META)
    assert not any(p.is_overlap for p in next(c for c in chunks if c.heading_path == ("B",)).parts)
    for index, chunk in enumerate(chunks[1:], 1):
        if chunks[index - 1].parts[-1].kind == "code":
            assert not any(p.is_overlap for p in chunk.parts)
    assert_invariants(doc, chunks, engine.config)


@pytest.mark.parametrize("overlap", [0, 1, 63])
def test_overlap_extremes_make_progress(overlap):
    doc = document(text("word " * 200))
    engine = chunker(64, overlap)
    chunks = engine.chunk(doc, META)
    assert len(chunks) < 100
    assert_invariants(doc, chunks, engine.config)
    if overlap == 0:
        assert not any(p.is_overlap for c in chunks for p in c.parts)


def test_same_document_metadata_and_deterministic_ids():
    doc = document(heading("Guide"), text("words " * 100))
    engine = chunker()
    first = engine.chunk(doc, META)
    assert first == engine.chunk(replace(doc, fetched_at=doc.fetched_at + timedelta(days=1)), META)
    for context in (
        DocumentMetadata(library_name="other", version="1.0.0"),
        DocumentMetadata(library_name="example", version="2.0.0"),
    ):
        other = engine.chunk(doc, context)
        assert first[0].document_id != other[0].document_id
        assert not {c.chunk_id for c in first} & {c.chunk_id for c in other}
        assert [c.content_hash for c in first] == [c.content_hash for c in other]
    changed_parser = engine.chunk(replace(doc, parser_revision="2"), META)
    assert first[0].document_id != changed_parser[0].document_id


def test_config_changes_chunk_identity_but_not_document_identity():
    doc = document(text("Short document."))
    a = chunker(64).chunk(doc, META)[0]
    b = chunker(96).chunk(doc, META)[0]
    assert a.document_id == b.document_id
    assert a.chunk_id != b.chunk_id
    with pytest.raises(FrozenInstanceError):
        a.version = "mutated"


def test_parsed_content_changes_document_identity_even_with_stale_source_hash():
    doc = document(text("Original text"))
    changed = replace(doc, blocks=(text("Changed text"),))
    assert (
        chunker().chunk(doc, META)[0].document_id != chunker().chunk(changed, META)[0].document_id
    )


@pytest.mark.parametrize("blocks", [(), (text(""),), (text(" \n\t"), code("  "))])
def test_empty_and_whitespace_documents_return_no_chunks(blocks):
    assert chunker().chunk(document(*blocks), META) == ()


@pytest.mark.parametrize(
    "block",
    [
        replace(text("valid"), kind="unknown"),
        replace(text("valid"), kind=[]),
        replace(text("valid"), text=None),
        text("binary\x00data"),
        text("\ud800"),
        replace(heading("Title"), level=0),
        replace(heading("Title"), level=7),
        replace(heading("Title"), level=True),
        heading(" "),
        replace(text("valid"), level=1),
        replace(text("valid"), language="python"),
        replace(code("run()"), language=123),
        replace(text("valid"), source_url="https://evil.example/"),
        replace(text("valid"), source_url="https://docs.example/2.0/guide"),
    ],
)
def test_malformed_blocks_fail_explicitly(block):
    doc = replace(document(text("placeholder")), blocks=(block,))
    with pytest.raises(MalformedDocument):
        chunker().chunk(doc, META)


@pytest.mark.parametrize(
    "changes",
    [
        {"content_sha256": "not-a-hash"},
        {"parser_revision": ""},
        {"blocks": []},
        {"source_url": "file:///tmp/doc"},
        {"source_url": URL + "#fragment"},
        {"source_url": "https://user:secret@docs.example/"},
    ],
)
def test_malformed_documents_fail_explicitly(changes):
    with pytest.raises(MalformedDocument):
        chunker().chunk(replace(document(text("valid")), **changes), META)


@pytest.mark.parametrize(
    "options",
    [
        {"max_chars": 0},
        {"max_chars": 32, "overlap_chars": 32},
        {"overlap_chars": -1},
        {"max_chunks": 0},
        {"max_chars": True},
    ],
)
def test_invalid_chunk_configuration(options):
    with pytest.raises(ValidationError):
        ChunkingConfig(**options)


@pytest.mark.parametrize(
    "changes",
    [
        {"library_name": ""},
        {"library_name": " example"},
        {"version": "latest"},
        {"version": "stable"},
        {"version": "main"},
        {"version": "1.0\n"},
        {"version": 123},
    ],
)
def test_explicit_valid_metadata_required(changes):
    with pytest.raises(ValidationError):
        DocumentMetadata(**(META.model_dump() | changes))


def test_chunk_count_limit_raises_without_partial_result():
    doc = document(*(heading(f"Section {i}") for i in range(4)))
    with pytest.raises(DocumentTooLarge):
        chunker(max_chunks=2).chunk(doc, META)


def test_unicode_character_budget_and_no_encoding_damage():
    doc = document(text("日本語の文章です。 🐍 example. " * 30))
    engine = chunker(64, 16)
    assert_invariants(doc, engine.chunk(doc, META), engine.config)


@pytest.mark.parametrize(
    "parser,source",
    [
        (parse_html, '<main><h1 id="intro">Guide</h1><p>Hello.</p><pre>  run()\n</pre></main>'),
        (parse_markdown, "# Guide\n\nHello.\n\n```python\n  run()\n```"),
    ],
)
def test_existing_parser_output_integrates_without_conversion(parser, source):
    _, blocks = parser(source, URL)
    doc = document(*blocks)
    chunks = chunker().chunk(doc, META)
    assert chunks[0].heading_path == ("Guide",)
    assert any(p.kind == "code" and p.text == "  run()\n" for c in chunks for p in c.parts)
    assert_invariants(doc, chunks, chunker().config)


def test_seeded_mixed_documents_preserve_all_nonoverlap_source_spans():
    rng = random.Random(42)
    for _ in range(30):
        blocks = []
        for index in range(20):
            choice = rng.randrange(3)
            if choice == 0:
                blocks.append(heading(f"Section {index}", rng.randrange(1, 7)))
            elif choice == 1:
                blocks.append(text("Natural words.\n\n" * rng.randrange(1, 25)))
            else:
                blocks.append(code("    run()\n" * rng.randrange(1, 25)))
        doc = document(*blocks)
        engine = chunker(rng.randrange(32, 129), rng.randrange(0, 30))
        assert_invariants(doc, engine.chunk(doc, META), engine.config)


def test_input_limits_fail_before_chunking(monkeypatch):
    from app.ingestion import chunking

    monkeypatch.setattr(chunking, "MAX_BLOCKS", 2)
    with pytest.raises(DocumentTooLarge):
        chunker().chunk(document(text("a"), text("b"), text("c")), META)
    monkeypatch.setattr(chunking, "MAX_INPUT_CHARS", 40)
    with pytest.raises(DocumentTooLarge):
        chunker().chunk(document(text("text and metadata together exceed this budget")), META)


def test_heading_metadata_is_bounded():
    with pytest.raises(DocumentTooLarge):
        chunker().chunk(document(heading("x" * 4097)), META)


def test_code_crlf_and_tabs_preserved_through_hard_splits():
    doc = document(code("\tvery_long_identifier_" * 10 + "\r\n\treturn 1\r\n"))
    engine = chunker(64, 16)
    assert_invariants(doc, engine.chunk(doc, META), engine.config)
