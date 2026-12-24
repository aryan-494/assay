"""Retrieval (Day 7: vector search only). Full-text search, fusion and reranking come in later days."""
from evalrag_ai.retrieval.errors import (
    EmbeddingModelMismatch,
    IndexConfigNotFound,
    InvalidQuery,
    RetrievalError,
    SearchTimeout,
)
from evalrag_ai.retrieval.retriever import VectorRetriever
from evalrag_ai.retrieval.types import SearchResult, SearchStats, VectorHit
from evalrag_ai.retrieval.vector import vector_search

__all__ = [
    "EmbeddingModelMismatch", "IndexConfigNotFound", "InvalidQuery", "RetrievalError", "SearchResult", "SearchStats",
    "SearchTimeout", "VectorHit", "VectorRetriever", "vector_search",
]
