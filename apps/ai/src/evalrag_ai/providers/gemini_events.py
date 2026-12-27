"""Validate Gemini streaming events and expose visible text only."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator

from evalrag_ai.providers.llm import (
    LLMBadResponse,
    LLMBlocked,
    LLMDone,
    LLMUnavailable,
    MAX_USAGE_TOKENS,
)


MAX_VISIBLE_CHARS = 100_000

_BLOCKED = {
    "SAFETY",
    "RECITATION",
    "PROHIBITED_CONTENT",
    "BLOCKLIST",
    "SPII",
    "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT",
    "IMAGE_RECITATION",
}

_TERMINAL = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
}


def _bad() -> LLMBadResponse:
    return LLMBadResponse(
        "The language model returned a malformed event."
    )


def _reject_constant(value: str):
    raise ValueError("Non-finite JSON constant")


def _unique_object(pairs):
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field")

        result[key] = value

    return result


def _object(value: object) -> dict:
    if not isinstance(value, dict):
        raise _bad()

    return value


def _usage_value(value: object) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value <= MAX_USAGE_TOKENS
    ):
        raise LLMBadResponse(
            "The language model reported invalid token usage."
        )

    return value


def _visible_parts(candidate: dict) -> list[str]:
    content = candidate.get("content")

    if content is None:
        return []

    content = _object(content)

    if content.get("role", "model") != "model":
        raise _bad()

    parts = content.get("parts", [])

    if not isinstance(parts, list):
        raise _bad()

    visible = []

    for part in parts:
        part = _object(part)

        # No tools, file outputs or executable content are supported.
        if any(
            key not in {"text", "thought", "thoughtSignature"}
            for key in part
        ):
            raise LLMBadResponse(
                "The language model returned unsupported content."
            )

        thought = part.get("thought", False)

        if not isinstance(thought, bool):
            raise _bad()

        if "text" not in part:
            continue

        text = part["text"]

        if not isinstance(text, str):
            raise _bad()

        if text and not thought:
            visible.append(text)

    return visible


def parse_gemini_events(
    events: Iterable[str],
) -> Iterator[str | LLMDone]:
    """Accept exactly one answer with an explicit terminal finish reason."""

    finish = None
    saw_visible_text = False
    visible_chars = 0

    usage: dict[str, int] = {}

    for payload in events:
        if not isinstance(payload, str):
            raise _bad()

        try:
            data = json.loads(
                payload,
                parse_constant=_reject_constant,
                object_pairs_hook=_unique_object,
            )
        except (ValueError, RecursionError):
            raise _bad() from None

        data = _object(data)

        if "error" in data:
            raise LLMUnavailable(
                "The language model reported a streaming error."
            )

        feedback = data.get("promptFeedback")

        if feedback is not None:
            feedback = _object(feedback)
            reason = feedback.get("blockReason")

            if reason is not None and not isinstance(reason, str):
                raise _bad()

            if reason and reason != "BLOCK_REASON_UNSPECIFIED":
                raise LLMBlocked(
                    "The language model refused the prompt."
                )

        metadata = data.get("usageMetadata")

        if metadata is not None:
            metadata = _object(metadata)

            for key in (
                "promptTokenCount",
                "candidatesTokenCount",
                "thoughtsTokenCount",
            ):
                if key in metadata:
                    usage[key] = _usage_value(metadata[key])

        candidates = data.get("candidates", [])

        if not isinstance(candidates, list):
            raise _bad()

        if len(candidates) > 1:
            raise LLMBadResponse(
                "Expected exactly one language model candidate."
            )

        if not candidates:
            continue

        if finish is not None:
            raise LLMBadResponse(
                "Received a candidate after the terminal event."
            )

        candidate = _object(candidates[0])
        index = candidate.get("index", 0)

        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or index != 0
        ):
            raise LLMBadResponse(
                "Unexpected language model candidate index."
            )

        reason = candidate.get("finishReason")

        if reason is not None:
            if not isinstance(reason, str):
                raise _bad()

            # Check safety before emitting any text from this event.
            if reason in _BLOCKED:
                raise LLMBlocked(
                    "The language model blocked the response."
                )

            if reason not in _TERMINAL:
                raise LLMBadResponse(
                    "Unexpected language model finish reason."
                )

            finish = _TERMINAL[reason]

        # Validate the whole candidate before yielding its text.
        visible = _visible_parts(candidate)

        visible_chars += sum(len(text) for text in visible)

        if visible_chars > MAX_VISIBLE_CHARS:
            raise LLMBadResponse(
                "The language model output exceeded its size limit."
            )

        for text in visible:
            if text.strip():
                saw_visible_text = True

            yield text

    if finish is None:
        raise LLMBadResponse(
            "The language model stream ended without a terminal event."
        )

    if not saw_visible_text:
        raise LLMBadResponse(
            "The language model returned no visible text."
        )

    output_tokens = usage.get("candidatesTokenCount")

    if output_tokens is not None:
        # Thinking tokens contribute to output usage when reported.
        output_tokens += usage.get("thoughtsTokenCount", 0)

    yield LLMDone(
        input_tokens=usage.get("promptTokenCount"),
        output_tokens=output_tokens,
        finish_reason=finish,
    )
