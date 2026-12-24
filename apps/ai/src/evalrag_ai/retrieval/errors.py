"""Errors raised by retrieval. Messages are safe to show to a user (no SQL, no connection strings, no vectors)."""
from __future__ import annotations


class RetrievalError(Exception):
    """Base class."""


class InvalidQuery(RetrievalError):
    """The question or a search parameter is unusable (empty, too long, top_k out of range, bad vector)."""


class IndexConfigNotFound(RetrievalError):
    """No such index recipe in this workspace (or it belongs to another workspace; the two are indistinguishable by design)."""


class EmbeddingModelMismatch(RetrievalError):
    """The configured embedder is not the one that produced the stored vectors. Searching would return meaningless results."""


class SearchTimeout(RetrievalError):
    """The database cancelled the search because it exceeded the time limit."""
