"""Errors whose message is safe to store in the database and show to a user."""


class IngestionError(Exception):
    """Base class. `str(error)` is user-safe: no file contents, keys or connection strings.

    `retryable` says whether trying again later could succeed. Day 6 uses it to choose between retry-with-backoff
    and a terminal failure. The default is False: a new kind of error never retries by accident.
    """

    retryable: bool = False

    def __init__(self, message: str = "", *, retryable: bool | None = None) -> None:
        super().__init__(message)
        if retryable is not None:
            self.retryable = retryable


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


class OwnershipLost(Exception):
    """This worker no longer owns the job (it was reaped and may be running elsewhere). Stop quietly; write nothing."""


class ShutdownRequested(Exception):
    """The worker is shutting down and the grace period is over. The job is released back to the queue."""
