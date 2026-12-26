from types import SimpleNamespace
from uuid import uuid4

import pytest

from evalrag_ai.retrieval.errors import InvalidQuery
from evalrag_ai.retrieval.hybrid_eval import EvalCase
from evalrag_ai.retrieval.rerank import RerankError
from evalrag_ai.retrieval.rerank_eval import (
    evaluate_rerank,
    format_table,
)


def hit(filename, document_id=None):
    return SimpleNamespace(
        filename=filename,
        document_id=document_id or uuid4(),
    )


def result(
    hits,
    *,
    total=5.0,
    retrieval=4.0,
    rerank=0.0,
    scoring=0.0,
    initialization=0.0,
):
    return SimpleNamespace(
        hits=hits,
        stats=SimpleNamespace(
            total_ms=total,
            retrieval_ms=retrieval,
            rerank_ms=rerank,
            scoring_ms=scoring,
            model_init_ms=initialization,
        ),
    )


def pair(baseline, reranked):
    return SimpleNamespace(
        baseline=baseline,
        reranked=reranked,
    )


class StubPairedRetriever:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def compare(self, workspace_id, question, **kwargs):
        self.calls.append((question, kwargs))
        return self.responses[question]


def test_metrics_match_hand_calculated_values():
    cases = [
        EvalCase("q1", frozenset({"a"})),
        EvalCase("q2", frozenset({"b"})),
        EvalCase("q3", frozenset({"c"})),
    ]

    retriever = StubPairedRetriever({
        "q1": pair(
            result([hit("a")]),
            result([hit("a")]),
        ),
        "q2": pair(
            result([hit("x"), hit("y"), hit("b")]),
            result([hit("b"), hit("x"), hit("y")]),
        ),
        "q3": pair(
            result([hit("x")]),
            result([hit("x")]),
        ),
    })

    scores = evaluate_rerank(
        retriever, uuid4(), cases, k=3, pool=20
    )

    baseline = scores["baseline"]
    reranked = scores["rerank"]

    assert baseline.ranks == [1, 3, None]
    assert baseline.hit_at_1 == pytest.approx(1 / 3)
    assert baseline.hit_at_k == pytest.approx(2 / 3)
    assert baseline.mrr == pytest.approx(4 / 9)

    assert reranked.ranks == [1, 1, None]
    assert reranked.mrr == pytest.approx(2 / 3)

    assert len(retriever.calls) == 3
    assert all(
        options["pool"] == 20
        for _, options in retriever.calls
    )


def test_uuid_labels_and_filename_labels_work_in_same_evaluation():
    wrong_id, correct_id = uuid4(), uuid4()

    wrong = hit("policy.pdf", wrong_id)
    correct = hit("policy.pdf", correct_id)

    cases = [
        EvalCase(
            "q1",
            relevant_document_ids=frozenset({correct_id}),
        ),
        EvalCase("q2", frozenset({"refunds.txt"})),
    ]

    retriever = StubPairedRetriever({
        "q1": pair(
            result([wrong, correct]),
            result([correct, wrong]),
        ),
        "q2": pair(
            result([hit("refunds.txt")]),
            result([hit("refunds.txt")]),
        ),
    })

    scores = evaluate_rerank(retriever, uuid4(), cases)

    assert scores["baseline"].ranks == [2, 1]
    assert scores["baseline"].mrr == 0.75

    assert scores["rerank"].ranks == [1, 1]
    assert scores["rerank"].mrr == 1.0


def test_cold_initialization_and_scoring_timings_remain_separate():
    cases = [
        EvalCase("q1", frozenset({"a"})),
        EvalCase("q2", frozenset({"b"})),
    ]

    retriever = StubPairedRetriever({
        "q1": pair(
            result([hit("a")]),
            result(
                [hit("a")],
                total=30,
                rerank=25,
                scoring=5,
                initialization=20,
            ),
        ),
        "q2": pair(
            result([hit("b")]),
            result(
                [hit("b")],
                total=10,
                rerank=5,
                scoring=5,
            ),
        ),
    })

    scores = evaluate_rerank(retriever, uuid4(), cases)

    assert scores["baseline"].total_model_init_ms == 0

    reranked = scores["rerank"]

    assert reranked.model_init_ms_by_case == [20, 0]
    assert reranked.total_model_init_ms == 20
    assert reranked.mean_scoring_ms == 5
    assert reranked.mean_retrieval_ms == 4
    assert reranked.mean_ms == 20


def test_comparison_table_contains_quality_and_latency_metrics():
    retriever = StubPairedRetriever({
        "q": pair(
            result([hit("a")]),
            result([hit("a")]),
        )
    })

    scores = evaluate_rerank(
        retriever,
        uuid4(),
        [EvalCase("q", frozenset({"a"}))],
    )

    table = format_table(scores, 3)

    for label in (
        "baseline",
        "rerank",
        "MRR@3",
        "retrieval ms",
        "score ms",
        "init total",
    ):
        assert label in table


def test_scoring_failure_is_not_silently_hidden():
    class FailingRetriever:
        def compare(self, *args, **kwargs):
            raise RerankError("scoring failed")

    with pytest.raises(RerankError, match="scoring failed"):
        evaluate_rerank(
            FailingRetriever(),
            uuid4(),
            [EvalCase("q", frozenset({"a"}))],
        )


@pytest.mark.parametrize("overrides", [
    {"cases": []},
    {"cases": [object()]},
    {"k": 0},
    {"k": True},
    {"k": 201},
    {"candidates": 0},
    {"candidates": 1.5},
    {"pool": 0},
    {"pool": True},
    {"mode": "magic"},
])
def test_invalid_evaluation_parameters_are_rejected(overrides):
    kwargs = {
        "cases": [EvalCase("q", frozenset({"a"}))],
        **overrides,
    }

    with pytest.raises(InvalidQuery):
        evaluate_rerank(None, uuid4(), **kwargs)
