import itertools

import pytest

from evalrag_ai.agent.agentic_limits import (
    AgenticLimits,
    Budget,
    BudgetExhausted,
    validate_history,
)
from evalrag_ai.agent.flow import START, FlowState, next_node
from evalrag_ai.retrieval.errors import InvalidQuery


def state(**kw):
    return FlowState(**kw)


def test_start_node():
    assert START == "classify"


def test_failure_always_finalizes():
    for node in ("classify", "rewrite", "retrieve", "grade"):
        assert next_node(node, state(failed=True)) == "finalize"


def test_classify_routes():
    assert next_node("classify", state(route="in_scope")) == "rewrite"
    assert next_node("classify", state(route="chitchat")) == "finalize"
    assert next_node("classify", state(route="unsafe")) == "finalize"
    assert next_node("classify", state()) == "finalize"


def test_rewrite_goes_to_retrieve():
    assert next_node("rewrite", state()) == "retrieve"


def test_retrieve_grades_only_when_candidates_pending():
    assert next_node("retrieve", state(pending_grade=3)) == "grade"
    assert next_node("retrieve", state()) == "finalize"
    assert next_node("retrieve", state(can_retry=True)) == "rewrite"


@pytest.mark.parametrize(
    "relevant,minimum,retry,expected",
    [
        (1, 1, False, "generate"),
        (1, 1, True, "generate"),
        (0, 1, True, "rewrite"),
        (0, 1, False, "finalize"),
        (1, 2, True, "rewrite"),
        (1, 2, False, "generate"),  # some, but under threshold
        (2, 2, False, "generate"),
        (5, 2, True, "generate"),
        (0, 2, False, "finalize"),
    ],
)
def test_grade_decision_table(relevant, minimum, retry, expected):
    s = state(
        relevant=relevant, min_relevant=minimum, can_retry=retry
    )
    assert next_node("grade", s) == expected


def test_every_state_reaches_a_known_node():
    known = {"classify", "rewrite", "retrieve", "grade",
             "generate", "finalize"}

    for node, failed, route, pending, rel, can in itertools.product(
        ["classify", "rewrite", "retrieve", "grade"],
        [False, True],
        [None, "in_scope", "chitchat", "unsafe"],
        [0, 2],
        [0, 1, 3],
        [False, True],
    ):
        out = next_node(node, state(
            failed=failed, route=route, pending_grade=pending,
            relevant=rel, can_retry=can,
        ))
        assert out in known


def test_unknown_node():
    with pytest.raises(ValueError):
        next_node("no_such_node", state())


def test_generate_is_never_chosen_without_relevant_evidence():
    for pending, can in itertools.product([0, 2], [False, True]):
        for node in ("retrieve", "grade"):
            assert next_node(node, state(
                pending_grade=0 if node == "grade" else pending,
                relevant=0, can_retry=can,
            )) != "generate"


# ---- limits and budget ---------------------------------------------

@pytest.mark.parametrize("field,value", [
    ("max_retrieval_retries", 4),
    ("max_retrieval_retries", -1),
    ("max_retrieval_retries", True),
    ("max_retrieval_retries", 1.0),
    ("min_relevant", 0),
    ("max_queries_per_round", 7),
    ("grade_pool", 21),
    ("max_llm_calls", 2),
    ("max_repairs", 9),
    ("max_grade_passage_chars", 10),
])
def test_invalid_limits(field, value):
    with pytest.raises(InvalidQuery):
        AgenticLimits(**{field: value})


def test_min_relevant_cannot_exceed_pool():
    with pytest.raises(InvalidQuery):
        AgenticLimits(min_relevant=5, grade_pool=3)


def test_defaults_match_blueprint_retries():
    assert AgenticLimits().max_retrieval_retries == 2


def test_generation_call_is_reserved():
    budget = Budget(AgenticLimits(max_llm_calls=4))

    for _ in range(3):
        budget.reserve_call()

    with pytest.raises(BudgetExhausted):
        budget.reserve_call()

    assert budget.llm_calls == 3


def test_repairs_are_capped_and_counted_as_calls():
    budget = Budget(AgenticLimits(max_llm_calls=12, max_repairs=1))

    budget.reserve_call(repair=True)

    with pytest.raises(BudgetExhausted):
        budget.reserve_call(repair=True)

    assert budget.repairs == 1 and budget.llm_calls == 1


def test_can_retry_needs_rewrite_grade_and_generation_calls():
    budget = Budget(AgenticLimits(max_llm_calls=5))
    budget.rounds = 1

    budget.llm_calls = 2  # 5 - 1 reserved - 2 = 2 left
    assert budget.can_retry()

    budget.llm_calls = 3  # only 1 left
    assert not budget.can_retry()


def test_can_retry_respects_retry_query_and_candidate_caps():
    budget = Budget(AgenticLimits(max_retrieval_retries=1))
    budget.rounds = 2
    assert not budget.can_retry()

    budget = Budget(AgenticLimits(max_unique_queries=2))
    budget.rounds = 1
    budget.queries = {"a", "b"}
    assert not budget.can_retry()

    budget = Budget(AgenticLimits(max_grade_candidates=3))
    budget.rounds = 1
    budget.graded = 3
    assert not budget.can_retry()


# ---- history ---------------------------------------------------------

def test_history_valid_and_copied():
    source = [{"role": "user", "content": "hi"}]
    out = validate_history(source)

    assert out == ({"role": "user", "content": "hi"},)
    assert out[0] is not source[0]
    assert validate_history(None) == ()
    assert validate_history([]) == ()


@pytest.mark.parametrize("bad", [
    {"role": "system", "content": "x"},
    {"role": "developer", "content": "x"},
    {"role": "USER", "content": "x"},
    {"role": "user", "content": "x", "name": "n"},
    {"role": "user"},
    {"content": "x"},
    {"role": "user", "content": 5},
    {"role": "user", "content": "   "},
    {"role": "user", "content": "x" * 1001},
    {"role": "user", "content": "a\x00"},
    {"role": "user", "content": "a\x1b[31m"},
    "string",
    None,
])
def test_history_rejects(bad):
    with pytest.raises(InvalidQuery):
        validate_history([bad])


def test_history_turn_cap():
    turn = {"role": "user", "content": "x"}
    validate_history([turn] * 6)

    with pytest.raises(InvalidQuery):
        validate_history([turn] * 7)

    for bad in ("abc", 5, {"role": "user"}):
        with pytest.raises(InvalidQuery):
            validate_history(bad)


@pytest.mark.parametrize("character", [
    "\ud800", "\udc00", "\u202e", "\u200b", "\u2066",
])
def test_history_rejects_unsafe_unicode(character):
    with pytest.raises(InvalidQuery):
        validate_history([
            {"role": "user", "content": "hello" + character}
        ])
