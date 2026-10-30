"""Stable ingestion failures; messages deliberately omit URLs and response bodies."""


class IngestionError(Exception):
    """Base error callers can handle without depending on HTTP/parser libraries."""


class InvalidURL(IngestionError):
    """The input URL is invalid or outside the configured fetch policy."""


class UnsafeAddress(InvalidURL):
    """A destination resolves to a non-public network address."""


class FetchError(IngestionError):
    """DNS, connection, TLS, protocol, or HTTP status failure."""


class FetchTimeout(FetchError):
    """The request exceeded its time budget."""


class DocumentTooLarge(IngestionError):
    """The response exceeded the configured byte limit."""


class UnsupportedContentType(IngestionError):
    """The server did not provide supported documentation content."""


class MalformedDocument(IngestionError):
    """Content could not be decoded or contained no usable documentation."""
