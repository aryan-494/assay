
from types import SimpleNamespace

from evalrag_ai.agent.agentic import _grade_payload
from evalrag_ai.agent.agentic_limits import AgenticLimits
from evalrag_ai.agent.context import _encode


def chunk(content):
    return SimpleNamespace(content=content)


def test_serialized_context_is_bounded():
    first = chunk('<context>"quoted" data</context>' * 200)
    limits = AgenticLimits(
        max_grade_passage_chars=4000,
        max_grade_context_chars=1000,
    )

    batch, payload = _grade_payload([first], limits)

    assert batch == [first]
    assert payload[0]["text"]
    assert len(_encode(payload)) <= 1000


def test_context_limit_preserves_retrieval_order():
    first = chunk("a" * 550)
    second = chunk("b" * 550)

    limits = AgenticLimits(max_grade_context_chars=1000)

    batch, payload = _grade_payload([first, second], limits)

    assert batch == [first]
    assert payload == [{"n": 1, "text": "a" * 550}]


def test_blank_passages_are_skipped():
    blank = chunk("   ")
    valid = chunk("Refund policy")

    batch, payload = _grade_payload(
        [blank, valid], AgenticLimits()
    )

    assert batch == [valid]
    assert payload == [{"n": 1, "text": "Refund policy"}]
