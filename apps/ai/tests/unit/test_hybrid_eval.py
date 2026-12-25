import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from evalrag_ai.retrieval.errors import InvalidQuery
from evalrag_ai.retrieval.hybrid_eval import (
    EvalCase,
    evaluate,
    first_relevant_rank,
    load_cases,
)

def hit(filename, document_id=None):
    return SimpleNamespace(
        filename=filename,
        document_id=document_id or uuid4(),
    )

class StubRetriever:
    def __init__(self, results):
        self.results = results

    def retrieve(self, workspace_id, question, *, mode, top_k, **kwargs):
        return SimpleNamespace(
            hits=self.results.get((mode, question), [])[:top_k],
            stats=SimpleNamespace(elapsed_ms=10.0),
        )

def test_first_relevant_rank():
    assert first_relevant_rank(["a", "b", "c"], ["b", "c"]) == 2
    assert first_relevant_rank(["a"], ["b"]) is None
    assert first_relevant_rank([], ["b"]) is None

def test_metrics_match_hand_computed_values():
    cases = [
        EvalCase("q1", frozenset({"a"})),
        EvalCase("q2", frozenset({"b"})),
        EvalCase("q3", frozenset({"c"})),
    ]

    retriever = StubRetriever({
        ("vector", "q1"): [hit("a")],
        ("vector", "q2"): [hit("x"), hit("y"), hit("b")],
        ("vector", "q3"): [hit("x")],
    })

    score = evaluate(
        retriever,
        uuid4(),
        cases,
        k=3,
        modes=("vector",),
    )["vector"]

    assert score.ranks == [1, 3, None]
    assert score.hit_at_1 == pytest.approx(1 / 3)
    assert score.hit_at_k == pytest.approx(2 / 3)
    assert score.mrr == pytest.approx(4 / 9)
    assert score.mean_elapsed_ms == 10.0

def test_document_ids_disambiguate_duplicate_filenames():
    wrong_id, correct_id = uuid4(), uuid4()

    retriever = StubRetriever({
        ("hybrid", "q"): [
            hit("policy.pdf", wrong_id),
            hit("policy.pdf", correct_id),
        ],
    })

    case = EvalCase(
        "q",
        relevant_document_ids=frozenset({correct_id}),
    )

    score = evaluate(
        retriever,
        uuid4(),
        [case],
        modes=("hybrid",),
    )["hybrid"]

    assert score.ranks == [2]
    assert score.hit_at_1 == 0
    assert score.mrr == 0.5

def test_modes_are_evaluated_independently():
    case = EvalCase("q", frozenset({"answer"}))

    retriever = StubRetriever({
        ("vector", "q"): [hit("wrong")],
        ("fts", "q"): [hit("answer")],
        ("hybrid", "q"): [hit("answer")],
    })

    scores = evaluate(retriever, uuid4(), [case])

    assert scores["vector"].mrr == 0
    assert scores["fts"].mrr == 1
    assert scores["hybrid"].mrr == 1

def test_load_cases_supports_filenames_and_ids(tmp_path):
    document_id = uuid4()
    path = tmp_path / "cases.json"

    path.write_text(json.dumps([
        {"question": " q1 ", "relevant": ["policy.pdf"]},
        {
            "question": "q2",
            "relevant_document_ids": [str(document_id)],
        },
    ]))

    cases = load_cases(str(path))

    assert cases[0].question == "q1"
    assert cases[0].relevant == {"policy.pdf"}
    assert cases[1].relevant_document_ids == {document_id}

@pytest.mark.parametrize("raw", [
    [],
    {},
    [{"question": "", "relevant": ["a"]}],
    [{"question": "q", "relevant": []}],
    [{"question": "q"}],
    [{"question": "q", "relevant": [1]}],
    [{"question": "q", "relevant": ["  "]}],
    [{"question": "q", "relevant_document_ids": ["invalid"]}],
    [{
        "question": "q",
        "relevant": ["a"],
        "relevant_document_ids": [str(uuid4())],
    }],
    [{"question": "q", "relevant": "a"}],
])
def test_invalid_cases_are_rejected(tmp_path, raw):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(raw))

    with pytest.raises(ValueError):
        load_cases(str(path))

@pytest.mark.parametrize("overrides", [
    {"cases": []},
    {"k": 0},
    {"k": True},
    {"k": 201},
    {"candidates": 0},
    {"modes": ()},
    {"modes": ("fts", "fts")},
    {"modes": ("magic",)},
])
def test_invalid_evaluation_options_are_rejected(overrides):
    kwargs = {
        "cases": [EvalCase("q", frozenset({"a"}))],
        **overrides,
    }

    with pytest.raises(InvalidQuery):
        evaluate(None, uuid4(), **kwargs)
