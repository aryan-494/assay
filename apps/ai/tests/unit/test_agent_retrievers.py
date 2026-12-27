from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from evalrag_ai.agent.errors import EvidenceIntegrityError
from evalrag_ai.agent.retrievers import (
    CallableRetriever,
    HybridContextRetriever,
    RerankContextRetriever,
    validate_context_chunks,
)
from evalrag_ai.agent.types import ContextChunk
from evalrag_ai.retrieval.errors import InvalidQuery
from evalrag_ai.retrieval.hybrid_types import RetrievedChunk
from evalrag_ai.retrieval.rerank import RerankedChunk


def hit(rank=1, text="Refund policy"):
    return RetrievedChunk(
        rank=rank,
        chunk_id=uuid4(),
        document_id=uuid4(),
        filename="refunds.txt",
        ordinal=0,
        content=text,
        char_start=0,
        char_end=len(text),
        page_start=None,
        page_end=None,
        score=0.8,
    )


def test_hybrid_adapter_uses_existing_public_contract():
    item = hit()

    hybrid = Mock()
    hybrid.retrieve.return_value = SimpleNamespace(
        hits=[item]
    )

    adapter = HybridContextRetriever(
        hybrid,
        mode="fts",
        candidates=1,
    )

    ws, cfg = uuid4(), uuid4()

    chunks = adapter.retrieve(
        ws, "refund", top_k=3, index_config_id=cfg
    )

    hybrid.retrieve.assert_called_once_with(
        ws,
        "refund",
        mode="fts",
        top_k=3,
        candidates=3,
        index_config_id=cfg,
    )

    assert chunks[0].chunk_id == item.chunk_id
    assert chunks[0].document_id == item.document_id
    assert chunks[0].content == item.content
    assert chunks[0].score == item.score


def test_reranking_adapter_preserves_both_ranks_and_scores():
    original = hit(rank=7)

    ranked = RerankedChunk(
        rank=1,
        chunk=original,
        hybrid_rank=7,
        rerank_score=8.5,
        rank_delta=6,
    )

    retriever = Mock()

    retriever.retrieve.return_value = SimpleNamespace(
        hits=[ranked],
        stats=SimpleNamespace(reranked=True),
    )

    adapter = RerankContextRetriever(
        retriever,
        pool=30,
    )

    ws, cfg = uuid4(), uuid4()

    chunks = adapter.retrieve(
        ws, "refund", top_k=3, index_config_id=cfg
    )

    retriever.retrieve.assert_called_once_with(
        ws,
        "refund",
        mode="hybrid",
        top_k=3,
        candidates=50,
        pool=30,
        index_config_id=cfg,
        rerank=True,
    )

    chunk = chunks[0]

    assert chunk.retrieval_rank == 1
    assert chunk.original_rank == 7
    assert chunk.rerank_score == 8.5
    assert chunk.score == original.score
    assert chunk.content == original.content


def test_reranker_cannot_silently_fall_back():
    retriever = Mock()

    retriever.retrieve.return_value = SimpleNamespace(
        hits=[],
        stats=SimpleNamespace(reranked=False),
    )

    with pytest.raises(EvidenceIntegrityError):
        RerankContextRetriever(retriever).retrieve(
            uuid4(),
            "refund",
            top_k=5,
            index_config_id=uuid4(),
        )


@pytest.mark.parametrize("kwargs", [
    {"mode": "unknown"},
    {"candidates": True},
    {"candidates": 201},
    {"candidates": 0},
    {"pool": 0},
    {"pool": 201},
])
def test_invalid_retriever_options(kwargs):
    with pytest.raises(InvalidQuery):
        RerankContextRetriever(Mock(), **kwargs)


def context_chunk():
    return ContextChunk(
        uuid4(), uuid4(), "refund.txt", 0,
        "Refund policy", None, None,
        0, 13, 0.8, 1,
    )


@pytest.mark.parametrize("updates", [
    {"retrieval_rank": 2},
    {"retrieval_rank": True},
    {"score": float("nan")},
    {"rerank_score": float("inf")},
    {"original_rank": 0},
    {"char_start": -1},
    {"char_end": -1},
    {"chunk_id": "invalid"},
    {"content": None},
    {"page_start": 3, "page_end": 2},
])
def test_invalid_retrieval_results_are_rejected(updates):
    item = replace(context_chunk(), **updates)

    with pytest.raises(EvidenceIntegrityError):
        validate_context_chunks([item], 5)


def test_duplicate_chunk_ids_are_rejected():
    first = context_chunk()
    second = replace(first, retrieval_rank=2)

    with pytest.raises(EvidenceIntegrityError):
        validate_context_chunks([first, second], 5)


def test_too_many_retrieval_results_are_rejected():
    first = context_chunk()

    second = replace(
        context_chunk(),
        retrieval_rank=2,
    )

    with pytest.raises(EvidenceIntegrityError):
        validate_context_chunks([first, second], 1)


def test_callable_adapter_uses_validated_contract():
    item = context_chunk()

    function = Mock(return_value=[item])
    retriever = CallableRetriever(function)

    ws, cfg = uuid4(), uuid4()

    assert retriever.retrieve(
        ws, "refund", top_k=3, index_config_id=cfg
    ) == [item]

    function.assert_called_once_with(
        ws,
        "refund",
        top_k=3,
        index_config_id=cfg,
    )


def test_empty_context_is_supported():
    assert validate_context_chunks([], 5) == []
