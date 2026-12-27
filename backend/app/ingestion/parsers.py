"""Parse bounded documents into ordered text, heading and verbatim code blocks."""

from urllib.parse import quote

from bs4 import BeautifulSoup, Comment, NavigableString, Tag
from markdown_it import MarkdownIt

from app.ingestion.errors import MalformedDocument
from app.ingestion.models import DocumentBlock

_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_TEXT_CONTAINER_TAGS = {"p", "td", "th", "dt", "dd", "li"}
_BLOCK_CHILD_TAGS = (
    "p",
    "pre",
    "ul",
    "ol",
    "li",
    "dl",
    "dt",
    "dd",
    "table",
    "blockquote",
    "div",
    "section",
    "article",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
)


def _inline_text(node: Tag) -> str:
    """Normalize raw HTML wrapping/entities while preserving inline code/identifier syntax."""
    return " ".join(node.get_text().split())


def parse_html(text: str, source_url: str) -> tuple[str | None, tuple[DocumentBlock, ...]]:
    soup = BeautifulSoup(text, "html.parser")
    raw_title = _inline_text(soup.title) if soup.title else ""
    title = raw_title or None
    for node in soup.select(
        "head, title, script, style, nav, footer, aside, noscript, template, iframe"
    ):
        if node.parent is not None:
            node.decompose()
    for line_break in soup.select("pre br"):
        line_break.replace_with("\n")
    for line_break in soup.select("br"):
        if line_break.find_parent("pre") is None:
            line_break.replace_with(" ")
    root = soup.find("main") or soup.find("article") or soup.body or soup
    blocks: list[DocumentBlock] = []
    # Iterative traversal avoids Python recursion failures on hostile/deeply nested HTML.
    pending = list(reversed(root.contents))
    while pending:
        node = pending.pop()
        if isinstance(node, Comment):
            continue
        if isinstance(node, NavigableString):
            content = " ".join(str(node).split())
            if content:
                blocks.append(DocumentBlock("text", content, source_url))
            continue
        if not isinstance(node, Tag):
            continue
        anchor = node.get("id")
        url = f"{source_url}#{quote(str(anchor), safe='')}" if anchor else source_url
        if node.name == "pre":
            code = node.find("code") or node
            classes = code.get("class", [])
            language = next((name[9:] for name in classes if name.startswith("language-")), None)
            blocks.append(DocumentBlock("code", node.get_text(), url, language=language))
        elif node.name in _HEADING_TAGS:
            content = _inline_text(node)
            if content:
                blocks.append(DocumentBlock("heading", content, url, level=int(node.name[1])))
        elif node.name in _TEXT_CONTAINER_TAGS and not node.find(_BLOCK_CHILD_TAGS):
            content = _inline_text(node)
            if content:
                blocks.append(DocumentBlock("text", content, url))
        else:
            pending.extend(reversed(node.contents))
    return title, finish(blocks)


def parse_markdown(text: str, source_url: str) -> tuple[str | None, tuple[DocumentBlock, ...]]:
    # Raw HTML is not rendered or executed. Its text remains untrusted source content.
    tokens = MarkdownIt("commonmark", {"html": False}).parse(text)
    blocks: list[DocumentBlock] = []
    title = None
    heading_level = None
    for token in tokens:
        if token.type == "heading_open":
            heading_level = int(token.tag[1])
        elif token.type == "heading_close":
            heading_level = None
        elif token.type == "inline" and token.content.strip():
            kind = "heading" if heading_level else "text"
            blocks.append(DocumentBlock(kind, token.content, source_url, level=heading_level))
            if heading_level == 1 and title is None:
                title = token.content
        elif token.type in {"fence", "code_block"}:
            language = token.info.split()[0] if token.info.strip() else None
            blocks.append(DocumentBlock("code", token.content, source_url, language=language))
    return title, finish(blocks)


def finish(blocks: list[DocumentBlock]) -> tuple[DocumentBlock, ...]:
    if not any(block.text.strip() for block in blocks):
        raise MalformedDocument("Document contains no usable text or code")
    return tuple(blocks)
