"""Errors whose message is safe to store in the database and show to a user."""


class IngestionError(Exception):
    """Base class. `str(error)` is user-safe: no file contents, keys or connection strings."""


class ParseError(IngestionError):
    """The file cannot be turned into text (malformed, empty, unsupported, over limits)."""


class StorageError(IngestionError):
    """Object storage failed or the stored object is not what the database says it is."""


class EmbeddingError(IngestionError):
    """The embedding provider failed or returned something unusable."""


class RecipeError(IngestionError):
    """The index recipe cannot be honoured by this worker."""


class JobPayloadError(IngestionError):
    """The job row does not describe a valid ingestion."""


class DocumentGone(Exception):
    """The document was soft-deleted (or removed) before results were written. Not a failure: the job is canceled."""
