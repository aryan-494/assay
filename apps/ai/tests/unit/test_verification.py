import itertools
import json

import pytest

from evalrag_ai.agent.agentic_limits import (
    AgenticLimits,
    Budget,
    BudgetExhausted,
)
from evalrag_ai.agent.flow import FlowState, next_node
from evalrag_ai.agent.structured import StructuredOutputError
from evalrag_ai.agent.verification import (
    VERDICTS,
    VerifyLimits,
    evaluate,
    parse_verification,
    server_check,
    split_units,
)
from evalrag_ai.retrieval.errors import InvalidQuery

PASSAGES = {
    1: "Error E-4417 means the payment gateway timed out. "
       "Retry the charge after 5 minutes.",
    2: "Refunds are issued within 30 days of purchase.",
}


def v(*items):
    return json.dumps({"units": [
        {"id": i, "verdict": label}
        for i, label in enumerate(items, 1)
    ]})


# ---- strict verdict parsing --------------------------------------

def test_parse_valid_in_any_order():
    text = json.dumps({"units": [
        {"id": 2, "verdict": "unsupported"},
        {"id": 1, "verdict": "supported"},
    ]})

    assert parse_verification(text, 2) == ("supported", "unsupported")


@pytest.mark.parametrize("payload", [
    {"units": []},
    {"units": [{"id": 1, "verdict": "supported"}]},  # missing 2
    {"units": [{"id": 1, "verdict": "supported"}] * 2},  # duplicate
    {"units": [{"id": 1, "verdict": "supported"},
               {"id": 3, "verdict": "supported"}]},  # unexpected id
    {"units": [{"id": 0, "verdict": "supported"},
               {"id": 1, "verdict": "supported"}]},
    {"units": [{"id": 1, "verdict": "great"},
               {"id": 2, "verdict": "supported"}]},
    {"units": [{"id": 1, "verdict": True},
               {"id": 2, "verdict": "supported"}]},
    {"units": [{"id": "1", "verdict": "supported"},
               {"id": 2, "verdict": "supported"}]},
    {"units": [{"id": True, "verdict": "supported"},
               {"id": 2, "verdict": "supported"}]},
    {"units": [{"id": 1.0, "verdict": "supported"},
               {"id": 2, "verdict": "supported"}]},
    {"units": [{"id": 1, "verdict": "supported", "why": "x"},
               {"id": 2, "verdict": "supported"}]},
    {"units": [{"id": 1}, {"id": 2, "verdict": "supported"}]},
    {"units": ["supported", "supported"]},
    {"units": "supported"},
    {"units": [{"id": 1, "verdict": "supported"},
               {"id": 2, "verdict": "supported"}], "extra": 1},
    {"verdicts": []},
])
def test_parse_rejects(payload):
    with pytest.raises(StructuredOutputError):
        parse_verification(json.dumps(payload), 2)


@pytest.mark.parametrize("text", [
    "", "nope", "[]", "null",
    '{"units": [{"id": 1, "id": 2, "verdict": "supported"}]}',
    '{"units": [{"id": 1, "verdict": NaN}]}',
    "x" * 9000,
])
def test_parse_rejects_malformed_text(text):
    with pytest.raises(StructuredOutputError):
        parse_verification(text, 1)


@pytest.mark.parametrize("units", [0, -1, True, "1", None])
def test_parse_rejects_bad_unit_counts(units):
    with pytest.raises(StructuredOutputError):
        parse_verification(v("supported"), units)


def test_verdict_vocabulary_is_closed():
    assert VERDICTS == {
        "supported", "unsupported", "contradicted",
        "misleading_citation", "non_factual",
    }


# ---- units ---------------------------------------------------------

def test_split_units_sentences_and_markers():
    text = (
        "A is true [1]. B is true [1][2]. "
        "[2]\nC is a decimal 3.5 days [2]."
    )

    assert split_units(text) == [
        "A is true [1].",
        "B is true [1][2]. [2]",
        "C is a decimal 3.5 days [2].",
    ]


def test_split_units_bullets_and_blank_lines():
    text = "Intro:\n- one [1]\n- two [2]\n\n3. three [1]"
    assert split_units(text) == ["Intro:", "one [1]", "two [2]", "three [1]"]


def test_split_units_empty():
    assert split_units("") == []
    assert split_units("  \n ") == []


# ---- server-side checks -----------------------------------------------

def test_supported_requires_a_citation():
    assert server_check(
        "The payment gateway timed out.", "supported", PASSAGES
    ) == "unsupported"


def test_supported_with_valid_citation_and_numbers_passes():
    assert server_check(
        "Error E-4417 means the payment gateway timed out [1].",
        "supported", PASSAGES,
    ) == "supported"


def test_fabricated_number_overrides_model_approval():
    assert server_check(
        "Retry the charge after 10 minutes [1].",
        "supported", PASSAGES,
    ) == "unsupported"


def test_number_must_come_from_the_cited_passage():
    # 30 appears in passage 2, not in passage 1.
    assert server_check(
        "Refunds take 30 days [1].", "supported", PASSAGES
    ) == "unsupported"
    assert server_check(
        "Refunds take 30 days [2].", "supported", PASSAGES
    ) == "supported"


def test_citation_to_unrelated_passage_is_misleading():
    assert server_check(
        "Refunds are issued quickly [1].", "supported", PASSAGES
    ) == "misleading_citation"


def test_unknown_passage_number_is_unsupported():
    assert server_check(
        "Refunds are issued [9].", "supported", PASSAGES
    ) == "unsupported"


def test_model_negative_labels_are_never_upgraded():
    for label in ("unsupported", "contradicted", "misleading_citation"):
        assert server_check(
            "Error E-4417 means the payment gateway timed out [1].",
            label, PASSAGES,
        ) == label


@pytest.mark.parametrize("unit", [
    "Here is what I found [1].",
    "There were 3 results.",
    "x" * 201,
])
def test_non_factual_cannot_hide_facts(unit):
    assert server_check(unit, "non_factual", PASSAGES) == "unsupported"


def test_short_framing_is_allowed_as_non_factual():
    assert server_check(
        "Here is what I found:", "non_factual", PASSAGES
    ) == "non_factual"


def test_evaluate_passes_only_when_everything_passes():
    units = [
        "Here is what I found:",
        "Error E-4417 means the payment gateway timed out [1].",
    ]

    problems, overrides, ok = evaluate(
        units, ("non_factual", "supported"), PASSAGES
    )
    assert ok and not problems and overrides == 0

    problems, _, ok = evaluate(
        units, ("non_factual", "unsupported"), PASSAGES
    )
    assert not ok and problems == [(2, "unsupported")]


def test_evaluate_requires_at_least_one_supported_unit():
    _, _, ok = evaluate(
        ["Here is what I found:"], ("non_factual",), PASSAGES
    )
    assert not ok


def test_evaluate_counts_server_overrides():
    problems, overrides, ok = evaluate(
        ["Retry after 10 minutes [1]."], ("supported",), PASSAGES
    )
    assert not ok and overrides == 1


# ---- limits and budget -------------------------------------------------

@pytest.mark.parametrize("field,value", [
    ("max_regenerations", 3),
    ("max_regenerations", -1),
    ("max_regenerations", True),
    ("max_units", 0),
    ("max_unit_chars", 10),
    ("verify_max_tokens", 8),
])
def test_invalid_verify_limits(field, value):
    with pytest.raises(InvalidQuery):
        VerifyLimits(**{field: value})


def test_defaults():
    limits = VerifyLimits()
    assert limits.max_regenerations == 1


def budget(calls=12, regen=1):
    return Budget(
        AgenticLimits(max_llm_calls=calls),
        verify_limits=VerifyLimits(max_regenerations=regen),
    )


def test_verification_reserves_generation_and_verify():
    b = budget(calls=4)

    b.reserve_call()
    b.reserve_call()

    with pytest.raises(BudgetExhausted):
        b.reserve_call()  # would eat the reserved generate+verify


def test_without_verification_only_generation_is_reserved():
    b = Budget(AgenticLimits(max_llm_calls=4))
    assert b.generation_reserve == 1

    for _ in range(3):
        b.reserve_call()

    with pytest.raises(BudgetExhausted):
        b.reserve_call()


def test_first_generation_and_verify_always_fit_the_reserve():
    b = budget(calls=4)
    b.reserve_call()
    b.reserve_call()

    b.reserve_generation()
    b.reserve_call(purpose="verify")

    assert b.total_calls == 4


def test_regeneration_needs_room_for_generate_and_verify():
    b = budget(calls=5)
    b.reserve_call()
    b.reserve_call()
    b.reserve_generation()
    b.reserve_call(purpose="verify")

    assert b.total_calls == 4
    assert not b.can_regenerate()

    with pytest.raises(BudgetExhausted):
        b.reserve_generation()


def test_regeneration_cap_is_hard():
    b = budget(calls=32, regen=2)
    b.reserve_generation()
    b.reserve_call(purpose="verify")

    for _ in range(2):
        assert b.can_regenerate()
        b.reserve_generation()
        b.reserve_call(purpose="verify")

    assert b.regenerations == 2
    assert not b.can_regenerate()

    with pytest.raises(BudgetExhausted):
        b.reserve_generation()


def test_zero_regenerations_never_regenerates():
    b = budget(regen=0)
    b.reserve_generation()
    assert not b.can_regenerate()


def test_verify_repair_is_counted_and_capped():
    b = Budget(
        AgenticLimits(max_llm_calls=12, max_repairs=1),
        verify_limits=VerifyLimits(),
    )
    b.reserve_generation()
    b.reserve_call(purpose="verify")
    b.reserve_call(purpose="verify", repair=True)

    assert b.repairs == 1 and b.verify_calls == 2

    with pytest.raises(BudgetExhausted):
        b.reserve_call(purpose="verify", repair=True)


def test_verify_cannot_exceed_total_budget():
    b = budget(calls=3)
    b.reserve_generation()
    b.reserve_call(purpose="verify")
    b.reserve_call(purpose="verify", repair=True)

    with pytest.raises(BudgetExhausted):
        b.reserve_call(purpose="verify", repair=True)


def test_budget_without_verify_never_regenerates():
    assert not Budget(AgenticLimits()).can_regenerate()


# ---- transition table ----------------------------------------------

def s(**kw):
    return FlowState(**kw)


def test_generate_goes_to_finalize_unless_verifying():
    assert next_node("generate", s(has_draft=True)) == "finalize"
    assert next_node("generate", s(verify=True)) == "finalize"
    assert next_node(
        "generate", s(verify=True, has_draft=True)
    ) == "verify"


def test_verify_routes():
    assert next_node("verify", s(verdict="supported")) == "finalize"
    assert next_node("verify", s(verdict="skipped")) == "finalize"
    assert next_node(
        "verify", s(verdict="unsupported", can_regenerate=True)
    ) == "generate"
    assert next_node(
        "verify", s(verdict="unsupported", can_regenerate=False)
    ) == "finalize"


def test_failure_always_finalizes_even_with_verification():
    for node in ("generate", "verify"):
        assert next_node(node, s(
            failed=True, verify=True, has_draft=True,
            verdict="unsupported", can_regenerate=True,
        )) == "finalize"


def test_loop_is_only_possible_with_budget():
    for verdict, can in itertools.product(
        ["supported", "unsupported", "skipped", None], [False, True]
    ):
        out = next_node("verify", s(verdict=verdict, can_regenerate=can))
        assert (out == "generate") == (verdict == "unsupported" and can)


@pytest.mark.parametrize("claim", [
    "All customers receive free refunds.",
    "The company has permanently closed.",
    "Your payment has been approved.",
    "Refunds take ninety days.",
])
def test_non_factual_verdict_cannot_exempt_uncited_claims(claim):
    assert server_check(claim, "non_factual", PASSAGES) == "unsupported"


def test_word_overlap_requires_complete_words():
    assert server_check(
        "Payment is active [1].",
        "supported",
        {1: "Prepayments are unavailable."},
    ) == "misleading_citation"


def test_written_quantity_matches_digits():
    assert server_check(
        "Refunds take thirty days [2].",
        "supported", PASSAGES,
    ) == "supported"


def test_digits_match_written_quantity():
    assert server_check(
        "Refunds take 30 days [1].",
        "supported",
        {1: "Refunds take thirty days."},
    ) == "supported"


def test_fabricated_written_quantity_is_rejected():
    assert server_check(
        "Refunds take ninety days [2].",
        "supported", PASSAGES,
    ) == "unsupported"


def test_decimal_comma_cannot_match_unrelated_integer():
    assert server_check(
        "Refunds take 1,5 days [1].",
        "supported",
        {1: "Refunds take 15 days."},
    ) == "unsupported"


def test_evaluation_requires_complete_verdict_coverage():
    with pytest.raises(StructuredOutputError):
        evaluate(["A [1]", "B [1]"], ("supported",), PASSAGES)


def test_utility_calls_cannot_restart_after_generation():
    b = budget(calls=12)

    b.reserve_generation()
    b.reserve_call(purpose="verify")

    with pytest.raises(BudgetExhausted):
        b.reserve_call(purpose="grade")


def test_verification_requires_a_generation():
    b = budget()

    with pytest.raises(BudgetExhausted):
        b.reserve_call(purpose="verify")

    assert b.total_calls == 0
    assert not b.can_regenerate()


def test_verification_disabled_budget_rejects_verifier_calls():
    b = Budget(AgenticLimits())

    with pytest.raises(BudgetExhausted):
        b.reserve_call(purpose="verify")
