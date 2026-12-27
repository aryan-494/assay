"""Build bounded, structured model context from untrusted documents."""

from __future__ import annotations

import json
import re

from collections.abc import Sequence

from evalrag_ai.agent.limits import (
    AnswerLimits,
    MAX_GENERATION_TOP_K,
    MAX_QUESTION_CHARS,
)
from evalrag_ai.agent.types import (
    BuiltContext,
    ContextChunk,
    PromptPassage,
)
from evalrag_ai.retrieval.errors import InvalidQuery


_UNSAFE_CONTROLS = re.compile(
    r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f"
    r"\u202a-\u202e\u2066-\u2069\ud800-\udfff]"
)


def clean_text(text: str) -> str:
    """Remove terminal controls and invalid Unicode code points."""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _UNSAFE_CONTROLS.sub("", text)


def validate_question(question: object) -> str:
    if (
        not isinstance(question, str)
        or len(question) > MAX_QUESTION_CHARS
        or chr(0) in question
    ):
        raise InvalidQuery("Invalid question.")

    text = clean_text(question).strip()

    if not text:
        raise InvalidQuery("The question is empty.")

    return text


def _encode(value: object) -> str:
    """Encode valid JSON without literal structural angle brackets."""

    return (
        json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


def _record(ordinal: int, text: str) -> str:
    return _encode({
        "id": ordinal,
        "text": text,
    })


def _fit(
    ordinal: int,
    text: str,
    budget: int,
) -> str:
    """Find the longest prefix whose complete JSON record fits."""

    low, high = 0, len(text)

    while low < high:
        mid = (low + high + 1) // 2

        if len(_record(ordinal, text[:mid])) <= budget:
            low = mid
        else:
            high = mid - 1

    return text[:low].rstrip()


def build_user_message(
    question: str,
    chunks: Sequence[ContextChunk],
    *,
    max_passage_chars: int,
    max_context_chars: int,
) -> BuiltContext:
    question = validate_question(question)

    # Reuse the centrally validated resource limits.
    AnswerLimits(
        max_passage_chars=max_passage_chars,
        max_context_chars=max_context_chars,
    )

    if (
        not isinstance(chunks, Sequence)
        or len(chunks) > MAX_GENERATION_TOP_K
        or any(not isinstance(c, ContextChunk) for c in chunks)
    ):
        raise InvalidQuery(
            "Invalid retrieved context."
        )

    records: list[str] = []
    passages: list[PromptPassage] = []
    seen = set()

    # Count the serialized array's opening and closing brackets.
    used_chars = 2

    for chunk in chunks:
        if chunk.chunk_id in seen:
            continue

        seen.add(chunk.chunk_id)

        if not isinstance(chunk.content, str):
            raise InvalidQuery("Invalid retrieved passage.")

        cleaned = clean_text(chunk.content).strip()

        if not cleaned:
            continue

        text = cleaned[:max_passage_chars].rstrip()
        ordinal = len(passages) + 1

        separator = 1 if records else 0

        remaining = (
            max_context_chars
            - used_chars
            - separator
        )

        encoded = _record(ordinal, text)

        context_truncated = len(encoded) > remaining

        if context_truncated:
            text = _fit(ordinal, text, remaining)

            if not text:
                break

            encoded = _record(ordinal, text)

        records.append(encoded)

        passages.append(PromptPassage(
            ordinal=ordinal,
            chunk=chunk,
            text=text,
            truncated=len(text) < len(cleaned),
        ))

        used_chars += separator + len(encoded)

        if context_truncated:
            break

    context = "[" + ",".join(records) + "]"

    message = (
        '{"context":'
        + context
        + ',"question":'
        + _encode(question)
        + "}"
    )

    return BuiltContext(
        message=message,
        passages=tuple(passages),
        context_chars=len(context),
    )
