"""Exact, immutable views over retrieved chunks; never change stored identities."""

from dataclasses import dataclass
from urllib.parse import urldefrag

from app.database.contracts import CorpusScope
from app.retrieval.models import HybridHit, RetrievalError


@dataclass(frozen=True)
class Passage:
    hit: HybridHit
    scope: CorpusScope
    start_char: int
    end_char: int
    text: str

    def __post_init__(self) -> None:
        chunk = self.hit.chunk
        if (
            (chunk.library_name, chunk.version) != (self.scope.library_name, self.scope.version)
            or type(self.start_char) is not int
            or type(self.end_char) is not int
            or not 0 <= self.start_char < self.end_char <= len(chunk.content)
            or self.text != chunk.content[self.start_char : self.end_char]
            or not self.text.strip()
        ):
            raise RetrievalError("Passage does not match its scoped parent slice")
        offset = 0
        for part in chunk.parts:
            end = offset + len(part.text)
            if part.kind == "code" and self.start_char < end and offset < self.end_char:
                if self.start_char > offset or self.end_char < end:
                    raise RetrievalError("Passage must preserve complete stored code blocks")
            offset = end + 2


def source_spans(passage: Passage) -> tuple[tuple[int, int, int], ...]:
    """Map a chunk-local slice to parsed-block ranges, excluding added separators."""
    spans = []
    offset = 0
    for part in passage.hit.chunk.parts:
        start = max(offset, passage.start_char)
        end = min(offset + len(part.text), passage.end_char)
        if start < end:
            spans.append(
                (part.block_index, part.start_char + start - offset, part.start_char + end - offset)
            )
        offset += len(part.text) + 2
    return tuple(spans)


def overlaps(left: Passage, right: Passage) -> bool:
    if left.text == right.text:
        return True
    if left.hit.chunk.document_id != right.hit.chunk.document_id:
        return False
    return any(
        block == other and start < stop and begin < end
        for block, start, end in source_spans(left)
        for other, begin, stop in source_spans(right)
    )


def extract_passages(hit: HybridHit, scope: CorpusScope) -> tuple[Passage, ...]:
    """Whole chunk, intact blocks, and up to three adjacent prose blocks.

    Offsets refer to parsed text, not raw HTML. Existing split block fragments
    are never shortened further; overlap-only parts cannot start an excerpt.
    """
    chunk = hit.chunk
    offsets = []
    offset = 0
    for part in chunk.parts:
        if (
            part.kind not in {"heading", "text", "code"}
            or type(part.block_index) is not int
            or part.block_index < 0
            or type(part.start_char) is not int
            or type(part.end_char) is not int
            or part.start_char < 0
            or part.end_char - part.start_char != len(part.text)
            or urldefrag(part.source_url)[0] != urldefrag(chunk.source_url)[0]
            or type(part.is_overlap) is not bool
            or part.is_overlap
            and part.kind != "text"
        ):
            raise RetrievalError("Invalid passage source provenance")
        offsets.append((offset, offset + len(part.text)))
        offset += len(part.text) + 2
    if not offsets or "\n\n".join(p.text for p in chunk.parts) != chunk.content:
        raise RetrievalError("Passage parent content does not match source parts")
    ranges = {(0, len(chunk.content))}
    for index, part in enumerate(chunk.parts):
        if part.kind == "heading" or part.is_overlap or not part.text.strip():
            continue
        ranges.add(offsets[index])
        if part.kind == "text":
            for end in range(index + 1, min(index + 3, len(chunk.parts))):
                if chunk.parts[end].kind != "text" or chunk.parts[end].is_overlap:
                    break
                ranges.add((offsets[index][0], offsets[end][1]))
    return tuple(
        Passage(hit, scope, start, end, chunk.content[start:end]) for start, end in sorted(ranges)
    )
