import json

import pytest

from evalrag_ai.providers import gemini_events as parser
from evalrag_ai.providers.llm import (
    LLMBadResponse,
    LLMBlocked,
    LLMDone,
    LLMUnavailable,
)


def parse(*events):
    return list(parser.parse_gemini_events(
        json.dumps(event) for event in events
    ))


def candidate(text, **kwargs):
    return {
        "candidates": [{
            "content": {
                "role": "model",
                "parts": [{"text": text}],
            },
            **kwargs,
        }]
    }


def test_normal_stream_and_terminal_metadata():
    result = parse(
        candidate("Hello "),
        candidate("world [1].", finishReason="STOP"),
        {
            "usageMetadata": {
                "promptTokenCount": 100,
                "candidatesTokenCount": 10,
            }
        },
    )

    assert result == [
        "Hello ",
        "world [1].",
        LLMDone(100, 10, "stop"),
    ]


def test_output_limit_is_reported_explicitly():
    assert parse(
        candidate("Partial answer [1].", finishReason="MAX_TOKENS")
    ) == [
        "Partial answer [1].",
        LLMDone(None, None, "length"),
    ]


def test_usage_updates_preserve_previous_fields():
    result = parse(
        {
            **candidate("Hello "),
            "usageMetadata": {
                "promptTokenCount": 25,
                "candidatesTokenCount": 2,
            },
        },
        {
            **candidate("world.", finishReason="STOP"),
            "usageMetadata": {
                "candidatesTokenCount": 5,
            },
        },
    )

    assert result[-1] == LLMDone(25, 5, "stop")


def test_reported_thinking_tokens_are_counted():
    result = parse({
        **candidate("Answer [1].", finishReason="STOP"),
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 10,
            "thoughtsTokenCount": 40,
        },
    })

    assert result[-1] == LLMDone(100, 50, "stop")


def test_thought_text_is_not_streamed():
    result = parse({
        "candidates": [{
            "content": {
                "parts": [
                    {"text": "Internal reasoning", "thought": True},
                    {"text": "Visible answer [1]."},
                ],
            },
            "finishReason": "STOP",
        }],
    })

    assert result == [
        "Visible answer [1].",
        LLMDone(None, None, "stop"),
    ]


def test_missing_terminal_event_is_not_success():
    with pytest.raises(LLMBadResponse, match="terminal"):
        parse(candidate("Incomplete answer [1]."))


@pytest.mark.parametrize("reason", [
    "OTHER",
    "MALFORMED_FUNCTION_CALL",
    "UNEXPECTED_TOOL_CALL",
    "",
    123,
])
def test_unknown_finish_reasons_fail(reason):
    with pytest.raises(LLMBadResponse):
        parse(candidate("Answer", finishReason=reason))


@pytest.mark.parametrize("reason", [
    "SAFETY",
    "RECITATION",
    "BLOCKLIST",
    "SPII",
    "PROHIBITED_CONTENT",
])
def test_blocked_event_emits_no_text(reason):
    stream = parser.parse_gemini_events([
        json.dumps(candidate(
            "This must not be emitted",
            finishReason=reason,
        ))
    ])

    with pytest.raises(LLMBlocked):
        next(stream)


def test_prompt_block():
    with pytest.raises(LLMBlocked):
        parse({
            "promptFeedback": {"blockReason": "SAFETY"}
        })


def test_provider_error_is_redacted():
    with pytest.raises(LLMUnavailable) as exc:
        parse({"error": {"message": "secret-provider-detail"}})

    assert "secret-provider-detail" not in str(exc.value)


@pytest.mark.parametrize("event", [
    [],
    "hello",
    {"promptFeedback": "invalid"},
    {"usageMetadata": []},
    {"candidates": "invalid"},
    {"candidates": [42]},
    {"candidates": [{"content": []}]},
    {"candidates": [{"content": {"parts": "invalid"}}]},
    {"candidates": [{"content": {"parts": [42]}}]},
    {"candidates": [{"content": {"parts": [{"text": 42}]}}]},
    {"candidates": [{"content": {
        "parts": [{"text": "x", "thought": "yes"}],
    }}]},
])
def test_invalid_nested_shapes_raise_typed_error(event):
    with pytest.raises(LLMBadResponse):
        parse(event)


@pytest.mark.parametrize("payload", [
    "{invalid-json}",
    '{"usageMetadata":{"promptTokenCount":NaN}}',
    '{"candidates":[],"candidates":[]}',
])
def test_invalid_json_is_rejected(payload):
    with pytest.raises(LLMBadResponse):
        list(parser.parse_gemini_events([payload]))


def test_multiple_candidates_are_rejected():
    one = candidate("first")["candidates"][0]
    two = candidate("second")["candidates"][0]

    with pytest.raises(LLMBadResponse, match="one"):
        parse({"candidates": [one, two]})


@pytest.mark.parametrize("index", [1, -1, True, "0"])
def test_invalid_candidate_index(index):
    with pytest.raises(LLMBadResponse):
        parse(candidate("Answer", index=index))


def test_candidate_after_terminal_is_rejected():
    with pytest.raises(LLMBadResponse, match="terminal"):
        parse(
            candidate("Answer", finishReason="STOP"),
            candidate("unexpected continuation"),
        )


@pytest.mark.parametrize("value", [
    True,
    -1,
    2**31,
    "100",
    2.5,
])
def test_invalid_usage_rejected(value):
    with pytest.raises(LLMBadResponse):
        parse({
            "usageMetadata": {
                "promptTokenCount": value,
            }
        })


def test_empty_answer_rejected():
    with pytest.raises(LLMBadResponse, match="visible"):
        parse(candidate("   ", finishReason="STOP"))


def test_unsupported_tool_content_is_rejected():
    with pytest.raises(LLMBadResponse, match="unsupported"):
        parse({
            "candidates": [{
                "content": {
                    "parts": [{
                        "functionCall": {"name": "unexpected_tool"}
                    }],
                },
            }],
        })


def test_output_char_budget(monkeypatch):
    monkeypatch.setattr(parser, "MAX_VISIBLE_CHARS", 5)

    with pytest.raises(LLMBadResponse, match="size limit"):
        parse(
            candidate("abc"),
            candidate("def", finishReason="STOP"),
        )


def test_entire_frame_is_validated_before_emission():
    events = [{
        "candidates": [{
            "content": {
                "parts": [
                    {"text": "Valid-looking text"},
                    {"text": 123},
                ],
            },
            "finishReason": "STOP",
        }],
    }]

    stream = parser.parse_gemini_events(
        json.dumps(event) for event in events
    )

    with pytest.raises(LLMBadResponse):
        next(stream)
