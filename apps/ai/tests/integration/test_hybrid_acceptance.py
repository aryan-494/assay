"""Synthetic five-question hybrid retrieval acceptance benchmark."""

import pytest

from evalrag_ai.retrieval.hybrid import HybridRetriever
from evalrag_ai.retrieval.hybrid_eval import EvalCase, evaluate
from helpers.hybrid_corpus import MODEL, corpus
from helpers.semantic import ConceptEmbeddings

pytestmark = pytest.mark.integration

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

def test_hybrid_beats_both_single_modes_on_five_questions(
    corpus, worker_conn
):
    retriever = HybridRetriever(
        worker_conn,
        ConceptEmbeddings(MODEL),
    )

    scores = evaluate(retriever, corpus.ws, CASES, k=3)

    vector = scores["vector"]
    fts = scores["fts"]
    hybrid = scores["hybrid"]

    for mode, score in scores.items():
        print(
            f"{mode:8s} "
            f"hit@1={score.hit_at_1:.3f} "
            f"hit@3={score.hit_at_k:.3f} "
            f"MRR@3={score.mrr:.3f} "
            f"mean_ms={score.mean_elapsed_ms:.2f} "
            f"ranks={score.ranks}"
        )

    assert hybrid.hit_at_k == 1.0
    assert fts.ranks[0] is None and fts.ranks[1] is None

    assert hybrid.mrr > vector.mrr
    assert hybrid.mrr > fts.mrr

    assert hybrid.hit_at_1 >= max(
        vector.hit_at_1,
        fts.hit_at_1,
    )
