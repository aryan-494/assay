"""Simulated reranking acceptance benchmarks on PostgreSQL."""

import pytest

from evalrag_ai.retrieval.hybrid import HybridRetriever
from evalrag_ai.retrieval.hybrid_eval import EvalCase
from evalrag_ai.retrieval.rerank import RerankingRetriever
from evalrag_ai.retrieval.rerank_eval import (
    evaluate_rerank,
    format_table,
)
from helpers.hybrid_corpus import MODEL, corpus
from helpers.rerankers import OracleReranker, OverlapReranker
from helpers.semantic import ConceptEmbeddings

pytestmark = pytest.mark.integration

CASES = [
    EvalCase(
        "How do I get my money back for something I bought?",
        frozenset({"refunds.txt"}),
    ),
    EvalCase(
        "How can workers access every internal application "
        "with one credential set?",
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
        "Why did the payment gateway time out with E-4417 "
        "and how long should I wait?",
        frozenset({"payment-error.txt"}),
    ),
]


def test_simulated_overlap_benchmark_uses_one_retrieval_per_question(
    corpus, worker_conn
):
    class CountingHybrid:
        def __init__(self):
            self.inner = HybridRetriever(
                worker_conn,
                ConceptEmbeddings(MODEL),
            )

            self.calls = 0

        def retrieve(self, *args, **kwargs):
            self.calls += 1
            return self.inner.retrieve(*args, **kwargs)

    hybrid = CountingHybrid()

    scores = evaluate_rerank(
        RerankingRetriever(hybrid, OverlapReranker()),
        corpus.ws,
        CASES,
        k=3,
        pool=50,
    )

    print("\nSIMULATED OVERLAP BENCHMARK")
    print(format_table(scores, 3))

    assert hybrid.calls == len(CASES)

    for score in scores.values():
        assert len(score.ranks) == len(CASES)
        assert 0 <= score.mrr <= 1
        assert 0 <= score.hit_at_1 <= score.hit_at_k <= 1

    assert scores["baseline"].mean_rerank_ms == 0.0


def test_simulated_oracle_promotes_a_buried_relevant_document(
    corpus, worker_conn
):
    hybrid = HybridRetriever(
        worker_conn,
        ConceptEmbeddings(MODEL),
    )

    question = "error means"

    pool = hybrid.retrieve(
        corpus.ws,
        question,
        top_k=20,
        candidates=50,
    )

    target = pool.hits[6]
    marker = target.content[:20]

    assert sum(
        marker in hit.content
        for hit in pool.hits
    ) == 1

    case = EvalCase(
        question,
        relevant_document_ids=frozenset({target.document_id}),
    )

    scores = evaluate_rerank(
        RerankingRetriever(
            hybrid,
            OracleReranker(marker),
            pool=20,
        ),
        corpus.ws,
        [case],
        k=3,
    )

    print("\nSIMULATED ORACLE BENCHMARK")
    print(format_table(scores, 3))

    assert scores["baseline"].ranks == [None]
    assert scores["baseline"].mrr == 0.0

    assert scores["rerank"].ranks == [1]
    assert scores["rerank"].mrr == 1.0
