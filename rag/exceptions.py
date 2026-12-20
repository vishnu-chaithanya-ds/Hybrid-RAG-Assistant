"""Custom exceptions so the UI can show clear, safe messages."""


class RagError(Exception):
    """Base class for all expected application errors."""


class ConfigError(RagError):
    """Missing or invalid configuration (e.g. no API key)."""


class IngestionError(RagError):
    """Problem while loading, chunking or indexing the PDF."""


class IndexIntegrityError(RagError):
    """Saved index files are missing or were modified."""


class RetrievalError(RagError):
    """Problem while retrieving context for a question."""


class InvalidQueryError(RagError):
    """The user's question failed validation."""


class GenerationError(RagError):
    """The LLM call failed (quota, network, model name, ...)."""
