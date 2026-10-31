"""Safe public errors; callers may inspect chained causes in trusted diagnostics."""


class EmbeddingError(Exception):
    """Embedding input, configuration or execution failed."""


class InvalidEmbedding(EmbeddingError):
    """A provider returned invalid vectors."""


class InputTooLong(EmbeddingError):
    """Input exceeds the selected profile's token limit; never truncated."""


class ModelUnavailable(EmbeddingError):
    """Optional runtime or approved local model files are unavailable."""
