from uuid import uuid4

import pytest

from evalrag_ai.retrieval.errors import InvalidQuery
from evalrag_ai.retrieval.hybrid import HybridRetriever

@pytest.mark.parametrize("kwargs", [
    {"rrf_k": 0},
    {"rrf_k": True},
    {"fts_weight": -1.0},
    {"vector_weight": float("nan")},
    {"fts_weight": float("inf")},
    {"fts_weight": 0.0, "vector_weight": 0.0},
    {"timeout_ms": 0},
    {"timeout_ms": 1.5},
])
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(InvalidQuery):
        HybridRetriever(None, None, **kwargs)

@pytest.mark.parametrize("overrides", [
    {"mode": "magic"},
    {"question": None},
    {"question": ""},
    {"question": "\x00"},
    {"question": "x" * 8001},
    {"top_k": 0},
    {"top_k": True},
    {"top_k": 201},
    {"candidates": 1.5},
    {"candidates": 0},
])
def test_invalid_request_is_rejected_before_database_access(overrides):
    retriever = HybridRetriever(None, None)

    kwargs = {
        "workspace_id": uuid4(),
        "question": "refund",
        "mode": "fts",
        **overrides,
    }

    with pytest.raises(InvalidQuery):
        retriever.retrieve(**kwargs)

@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_embedding_modes_require_an_embedder(mode):
    retriever = HybridRetriever(None, None)

    with pytest.raises(InvalidQuery):
        retriever.retrieve(uuid4(), "refund", mode=mode)
