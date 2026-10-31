"""Safe public generation failures; raw provider details stay in exception causes."""


class GenerationError(Exception):
    """Generation failed; no partial answer may be published."""


class GenerationUnavailable(GenerationError):
    """The configured local service or model is unavailable."""


class GenerationTimeout(GenerationError):
    """The bounded generation deadline expired."""


class InvalidGeneration(GenerationError):
    """The provider returned an invalid or incomplete response."""


class PromptTooLarge(ValueError):
    """The question and instructions alone exceed the prompt budget."""


class AnswerBusy(GenerationUnavailable):
    """An answer request is already active; there is no waiting queue."""
