import random
from uuid import uuid4

import pytest

from evalrag_ai.agent.citations import (
    MAX_MARKER_CHARS,
    StreamingCitationFilter,
    build_citations,
    validate_markers,
)
from evalrag_ai.agent.context import build_user_message
from evalrag_ai.agent.types import ContextChunk
from evalrag_ai.providers.llm import LLMBadResponse


def consume(parts, n=3):
    parser = StreamingCitationFilter(n)

    output = "".join(parser.feed(part) for part in parts)
    output += parser.finish()

    assert output == parser.text

    return parser


@pytest.mark.parametrize("text,expected,cited,invalid", [
    ("Answer [1].", "Answer [1].", [1], []),
    ("A [3] B [2].", "A [3] B [2].", [2, 3], []),
    ("A [99].", "A .", [], [99]),
    ("A [0].", "A .", [], [0]),
    ("A [99999999].", "A .", [], [99999999]),
    ("A [1, 7, 2].", "A [1][2].", [1, 2], [7]),
    ("A [1;1;2].", "A [1][2].", [1, 2], []),
    ("A [ 2 ].", "A [2].", [2], []),
    ("A [01].", "A [1].", [1], []),
    ("A [1-3].", "A .", [], []),
    ("A [-1].", "A .", [], []),
    ("A [1x].", "A .", [], []),
    ("A [９９].", "A .", [], []),
    ("A [example].", "A [example].", [], []),
    ("plain text", "plain text", [], []),
    ("A [99", "A ", [], []),
    ("A [example", "A [example", [], []),
])
def test_marker_rules(text, expected, cited, invalid):
    assert validate_markers(text, 3) == (
        expected,
        cited,
        invalid,
    )


@pytest.mark.parametrize("text", [
    "Answer [1] and invalid [99].",
    "[1, 2, 9] and [3].",
    "A [" + " " * 200 + "99] B [1].",
    "A [" + "9" * 200 + "] B [1].",
    "A [99",
    "A [[1]]",
    "A [example] [1-3] [2].",
    "  INSUFFICIENT_CONTEXT",
    "INSUFFICIENT_CONTEXT\nextra [1]",
    "INSUFFICIENT_CONTEXTUAL information [1].",
])
def test_all_two_way_splits_are_equivalent(text):
    reference = consume([text])

    for index in range(len(text) + 1):
        result = consume([
            text[:index],
            text[index:],
        ])

        assert result.text == reference.text
        assert result.cited == reference.cited
        assert result.invalid == reference.invalid
        assert result.is_sentinel == reference.is_sentinel

        assert result.malformed_markers == (
            reference.malformed_markers
        )


def test_random_fragmentation():
    text = (
        "A [1] B [99] C [2,3]. "
        + "["
        + " " * 200
        + "777] D [3]."
    )

    reference = consume([text])
    rng = random.Random(7)

    for _ in range(200):
        parts = []
        cursor = 0

        while cursor < len(text):
            length = rng.randint(1, 12)
            parts.append(text[cursor:cursor + length])
            cursor += length

        result = consume(parts)

        assert result.text == reference.text
        assert result.cited == reference.cited
        assert result.invalid == reference.invalid

        assert result.malformed_markers == (
            reference.malformed_markers
        )


def test_oversized_marker_cannot_leak_into_output():
    parts = [
        "A [",
        " " * (MAX_MARKER_CHARS + 10),
        "99] B [1]",
    ]

    parser = consume(parts)

    assert parser.text == "A  B [1]"
    assert parser.cited == {1}
    assert parser.malformed_markers == 1


def test_partial_valid_marker_is_held_back():
    parser = StreamingCitationFilter(3)

    assert parser.feed("Answer [") == "Answer "
    assert parser.feed("1") == ""
    assert parser.feed("]") == "[1]"
    assert parser.finish() == ""


def test_exact_sentinel_is_suppressed():
    parser = consume([
        "INSUFFICIENT_",
        "CONTEXT",
    ])

    assert parser.is_sentinel
    assert parser.text == ""


def test_sentinel_with_trailing_explanation_is_suppressed():
    parser = consume([
        "INSUFFICIENT_CONTEXT",
        "\nExplanation [1]",
    ])

    assert parser.is_sentinel
    assert parser.text == ""


def test_sentinel_prefix_is_not_enough_to_trigger_refusal():
    parser = consume([
        "INSUFFICIENT_CONTEXT",
        "UAL evidence [1]",
    ])

    assert not parser.is_sentinel
    assert parser.text == "INSUFFICIENT_CONTEXTUAL evidence [1]"


def test_terminal_controls_cannot_be_streamed():
    parser = consume([
        "A", chr(27), chr(0), "\u202e", " [1]",
    ])

    assert parser.text == "A [1]"


def test_finish_idempotency_and_no_more_input():
    parser = consume(["Answer [1]."])

    assert parser.finish() == ""

    with pytest.raises(LLMBadResponse):
        parser.feed("unexpected text")


@pytest.mark.parametrize("count", [
    True, -1, 21, 1.5,
])
def test_invalid_passage_count(count):
    with pytest.raises(ValueError):
        StreamingCitationFilter(count)


def test_generated_text_budget(monkeypatch):
    monkeypatch.setattr(
        "evalrag_ai.agent.citations.MAX_GENERATED_CHARS",
        10,
    )

    with pytest.raises(LLMBadResponse, match="size limit"):
        consume(["12345", "678901"])


def test_citation_preview_uses_only_supplied_evidence():
    chunk = ContextChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        filename="refund.txt",
        ordinal=0,
        content="Refund within 30 days. Private excluded text.",
        page_start=2,
        page_end=2,
        char_start=10,
        char_end=56,
        score=0.8,
        retrieval_rank=1,
    )

    context = build_user_message(
        "refund",
        [chunk],
        max_passage_chars=21,
        max_context_chars=1000,
    )

    citations = build_citations(context.passages, {1})

    assert len(citations) == 1
    assert citations[0].chunk_id == chunk.chunk_id
    assert citations[0].document_id == chunk.document_id
    assert citations[0].snippet == "Refund within 30 days"
    assert "Private excluded text" not in citations[0].snippet

    with pytest.raises(LLMBadResponse, match="supplied evidence"):
        build_citations(context.passages, {2})


def test_no_evidence_means_no_valid_citations():
    parser = consume(["Answer [1]."], n=0)

    assert parser.cited == set()
    assert parser.invalid == {1}


def test_nested_marker_removal_cannot_create_an_invalid_citation():
    parser = consume(["[[99]", "999]"])

    assert "[999]" not in parser.text
    assert parser.cited == set()


def test_oversized_invisible_prefix_cannot_bypass_filter():
    parser = consume([
        "A [",
        "\u200b" * 200,
        "99] B [1]",
    ])

    assert parser.text == "A  B [1]"
    assert parser.cited == {1}
    assert parser.malformed_markers == 1
