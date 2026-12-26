"""Opt-in real CPU cross-encoder benchmark against PostgreSQL.

The cross-encoder is real. Vector embeddings are simulated.
This file is intentionally excluded from automatic pytest collection.
"""

import os

import pytest

from evalrag_ai.retrieval.cross_encoder import CrossEncoderReranker
from evalrag_ai.retrieval.hybrid import HybridRetriever
from evalrag_ai.retrieval.hybrid_eval import EvalCase
from evalrag_ai.retrieval.rerank import RerankingRetriever
from evalrag_ai.retrieval.rerank_eval import evaluate_rerank, format_table
from helpers.hybrid_corpus import MODEL, corpus
from helpers.semantic import ConceptEmbeddings

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("ASSAY_REAL_RERANK_CHECK") != "1",
        reason="Real-model benchmark requires explicit opt-in",
    ),
]


CASES = [
    EvalCase(
        "How do I get my money back for something I bought?",
        frozenset({"refunds.txt"}),
    ),
    EvalCase(
        "How can workers access every internal application with one credential set?",
        frozenset({"sso.txt"}),
    ),
    EvalCase(
        "What does E-4417 mean?",
        frozenset({"payment-error.txt"}),
    ),
    EvalCase(
        "Why am I seeing E-5530?",
        frozenset({"inventory-error.txt"}),
    ),
    EvalCase(
        "Why did the payment gateway time out with E-4417 and how long should I wait?",
        frozenset({"payment-error.txt"}),
    ),
]


def test_real_cross_encoder_paired_benchmark(corpus, worker_conn):
    revision = os.environ["MODEL_REVISION"]

    reranker = CrossEncoderReranker(
        revision=revision,
        device="cpu",
        local_files_only=True,
    )

    hybrid = HybridRetriever(
        worker_conn,
        ConceptEmbeddings(MODEL),
    )

    retriever = RerankingRetriever(
        hybrid,
        reranker,
        pool=50,
    )

    scores = evaluate_rerank(
        retriever,
        corpus.ws,
        CASES,
        k=3,
        mode="hybrid",
        pool=50,
        candidates=50,
    )

    print("\nREAL CROSS-ENCODER / SIMULATED VECTOR EMBEDDINGS")
    print(f"Model: {reranker.model_id}")
    print(f"Revision: {revision}")
    print(format_table(scores, 3))

    baseline = scores["baseline"]
    reranked = scores["rerank"]

    for score in (baseline, reranked):
        assert len(score.ranks) == len(CASES)
        assert 0 <= score.hit_at_1 <= 1
        assert 0 <= score.hit_at_k <= 1
        assert 0 <= score.mrr <= 1

    assert baseline.mean_retrieval_ms == reranked.mean_retrieval_ms
    assert reranked.mean_scoring_ms > 0
    assert reranked.total_model_init_ms > 0
    assert reranked.model_init_ms_by_case[0] > 0
    assert all(
        ms == 0
        for ms in reranked.model_init_ms_by_case[1:]
    )

    print("\nModel initialization by case:")
    print(reranked.model_init_ms_by_case)

    print("\nREAL CROSS-ENCODER BENCHMARK COMPLETED")
