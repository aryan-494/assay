"""Errors for test-set generation. Messages are safe to store in jobs.last_error: no prompts, passages or model output."""
from __future__ import annotations

from evalrag_ai.ingestion.errors import IngestionError


class TestgenError(IngestionError):
    """Base class. `retryable` follows the worker's convention (default: do not retry)."""

    __test__ = False  # not a pytest class


class TestgenPayloadError(TestgenError):
    """The job payload is not a valid generation request. Retrying cannot help."""

    __test__ = False


class DatasetUnavailable(TestgenError):
    """The dataset is missing, frozen or not a synthetic dataset. Generation must never write into it."""

    __test__ = False


class ProviderFailing(TestgenError):
    """The model provider failed repeatedly. Progress is kept; the job is retried later."""

    retryable = True
    __test__ = False


class BudgetExceeded(Exception):
    """A configured bound (model calls, candidates, runtime) was reached. A normal, partial end of the run."""

    def __init__(self, what: str) -> None:
        super().__init__(what)
        self.what = what
