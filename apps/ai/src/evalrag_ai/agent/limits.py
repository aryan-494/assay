"""Hard resource limits for answer generation."""

from __future__ import annotations

import math
from dataclasses import dataclass

from evalrag_ai.providers.llm import (
    MIN_OUTPUT_TOKENS,
    MAX_OUTPUT_TOKENS,
)
from evalrag_ai.retrieval.errors import InvalidQuery


MAX_QUESTION_CHARS = 8000
MAX_GENERATION_TOP_K = 20
MAX_PASSAGE_CHARS = 16_000
MAX_CONTEXT_CHARS = 64_000


def _integer(value, name, minimum, maximum):
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise InvalidQuery(
            f"{name} must be an integer between "
            f"{minimum} and {maximum}."
        )


def _number(value, name, minimum, maximum):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not minimum <= value <= maximum
        or not math.isfinite(value)
    ):
        raise InvalidQuery(
            f"{name} must be between {minimum} and {maximum}."
        )


@dataclass(frozen=True, slots=True)
class AnswerLimits:
    top_k: int = 5
    max_output_tokens: int = 1024
    temperature: float = 0.2
    deadline_seconds: float = 60.0
    max_passage_chars: int = 4000
    max_context_chars: int = 24000

    def __post_init__(self) -> None:
        _integer(
            self.top_k,
            "top_k",
            1,
            MAX_GENERATION_TOP_K,
        )

        _integer(
            self.max_output_tokens,
            "max_output_tokens",
            MIN_OUTPUT_TOKENS,
            MAX_OUTPUT_TOKENS,
        )

        _number(self.temperature, "temperature", 0, 1)

        _number(
            self.deadline_seconds,
            "deadline_seconds",
            0.001,
            600,
        )

        _integer(
            self.max_passage_chars,
            "max_passage_chars",
            1,
            MAX_PASSAGE_CHARS,
        )

        _integer(
            self.max_context_chars,
            "max_context_chars",
            256,
            MAX_CONTEXT_CHARS,
        )
