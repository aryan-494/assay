import pytest

from evalrag_ai.providers.llm import (
    LLMBadResponse,
    LLMTimeout,
)
from evalrag_ai.providers.sse import iter_sse_data


def decode(chunks, **kwargs):
    return list(iter_sse_data(chunks, **kwargs))


def test_multiple_events():
    assert decode([
        b"data: first\n\ndata: second\n\n",
    ]) == ["first", "second"]


@pytest.mark.parametrize("newline", [
    "\n",
    "\r\n",
    "\r",
])
def test_supported_line_endings(newline):
    wire = (
        f"data: first{newline}{newline}"
        f"data: second{newline}{newline}"
    ).encode()

    assert decode([wire]) == ["first", "second"]


def test_every_network_split_preserves_utf8_and_events():
    wire = (
        "data: café ₹ नमस्ते\r\n\r\n"
        "data: second event\r\n\r\n"
    ).encode("utf-8")

    expected = ["café ₹ नमस्ते", "second event"]

    for i in range(len(wire) + 1):
        assert decode([
            wire[:i],
            wire[i:],
        ]) == expected

    assert decode([
        wire[i:i + 1]
        for i in range(len(wire))
    ]) == expected


def test_multiline_data_event():
    assert decode([
        b"data: first\ndata: second\n\n",
    ]) == ["first\nsecond"]


def test_comments_and_other_fields_are_ignored():
    assert decode([
        b": heartbeat\n\n"
        b"event: message\n"
        b"id: 123\n"
        b"retry: 2000\n"
        b"data: hello\n\n",
    ]) == ["hello"]


def test_optional_single_leading_space():
    assert decode([
        b"data:  hello\n\n",
        b"data:world\n\n",
    ]) == [" hello", "world"]


def test_utf8_bom_is_supported():
    assert decode([
        b"\xef\xbb\xbfdata: hello\n\n",
    ]) == ["hello"]


def test_empty_stream():
    assert decode([]) == []


def test_comment_only_stream():
    assert decode([
        b": heartbeat\n\n",
    ]) == []


@pytest.mark.parametrize("wire", [
    b"data: incomplete",
    b"data: incomplete\n",
    b"data: first\n\ndata: incomplete\n",
])
def test_incomplete_events_are_rejected(wire):
    with pytest.raises(LLMBadResponse, match="incomplete"):
        decode([wire])


def test_invalid_utf8_is_rejected():
    with pytest.raises(LLMBadResponse, match="UTF-8"):
        decode([b"data: \xff\n\n"])


def test_non_bytes_are_rejected():
    with pytest.raises(LLMBadResponse):
        decode(["not bytes"])


def test_oversized_line_is_rejected():
    with pytest.raises(LLMBadResponse, match="event"):
        decode(
            [b"data: " + b"x" * 100],
            max_event_bytes=40,
        )


def test_event_budget_applies_across_multiple_lines():
    with pytest.raises(LLMBadResponse, match="event"):
        decode(
            [b"data: 1234567890\n" * 10],
            max_event_bytes=40,
        )


def test_event_budget_applies_across_network_chunks():
    with pytest.raises(LLMBadResponse, match="event"):
        decode(
            [b"data: "] + [b"x"] * 100,
            max_event_bytes=40,
        )


def test_stream_budget_applies_across_all_events():
    with pytest.raises(LLMBadResponse, match="stream"):
        decode(
            [b"data: x\n\n"] * 10,
            max_stream_bytes=30,
        )


def test_event_budget_resets_after_each_event():
    assert decode(
        [b"data: x\n\n"] * 5,
        max_event_bytes=15,
    ) == ["x"] * 5


def test_expired_deadline_rejected_before_reading():
    def source():
        pytest.fail("Expired stream must not be read")
        yield b""

    with pytest.raises(LLMTimeout):
        decode(
            source(),
            deadline=1.0,
            clock=lambda: 2.0,
        )


def test_deadline_checked_after_network_read():
    now = [0.0]

    def source():
        now[0] = 5.0
        yield b"data: too late\n\n"

    with pytest.raises(LLMTimeout):
        decode(
            source(),
            deadline=2.0,
            clock=lambda: now[0],
        )


@pytest.mark.parametrize("field,value", [
    ("max_event_bytes", 0),
    ("max_event_bytes", True),
    ("max_stream_bytes", -1),
    ("max_stream_bytes", 1.5),
])
def test_invalid_limits_are_rejected(field, value):
    with pytest.raises(ValueError):
        decode([], **{field: value})
