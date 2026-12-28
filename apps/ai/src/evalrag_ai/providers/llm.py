"""Provider-independent streaming language model contract."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Literal, Protocol


MIN_OUTPUT_TOKENS = 16
MAX_OUTPUT_TOKENS = 8192
MAX_SYSTEM_CHARS = 16_000
MAX_USER_CHARS = 160_000
MAX_USAGE_TOKENS = 2_147_483_647


class LLMError(Exception):
    """Base error whose message is safe for callers."""

    code = "llm_error"
    retryable = False


class LLMConfigError(LLMError):
    code = "llm_config"


class LLMUnavailable(LLMError):
    code = "llm_unavailable"
    retryable = True


class LLMTimeout(LLMError):
    code = "llm_timeout"
    retryable = True


class LLMBlocked(LLMError):
    code = "llm_blocked"


class LLMBadResponse(LLMError):
    code = "llm_bad_response"


def _finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False

    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _validate_prompt(value: object, limit: int, name: str) -> None:
    if (
        not isinstance(value, str)
        or not value.strip()
        or chr(0) in value
        or len(value) > limit
    ):
        raise LLMConfigError(
            f"Invalid {name} prompt."
        )


@dataclass(frozen=True, slots=True)
class LLMRequest:
    # Prompts may contain confidential workspace data.
    system: str = field(repr=False)
    user: str = field(repr=False)

    max_output_tokens: int = 1024
    temperature: float = 0.2

    # Absolute monotonic-clock deadline.
    deadline: float | None = None

    # "json" asks the provider for a JSON-only response. It is a hint:
    # callers must still validate the output strictly.
    response_format: Literal["text", "json"] = "text"

    def __post_init__(self) -> None:
        if self.response_format not in ("text", "json"):
            raise LLMConfigError("Invalid response format.")

        _validate_prompt(
            self.system, MAX_SYSTEM_CHARS, "system"
        )
        _validate_prompt(
            self.user, MAX_USER_CHARS, "user"
        )

        if (
            isinstance(self.max_output_tokens, bool)
            or not isinstance(self.max_output_tokens, int)
            or not MIN_OUTPUT_TOKENS
            <= self.max_output_tokens
            <= MAX_OUTPUT_TOKENS
        ):
            raise LLMConfigError(
                "Invalid maximum output-token limit."
            )

        if (
            not _finite_number(self.temperature)
            or not 0 <= self.temperature <= 1
        ):
            raise LLMConfigError(
                "Temperature must be between 0 and 1."
            )

        if (
            self.deadline is not None
            and not _finite_number(self.deadline)
        ):
            raise LLMConfigError("Invalid request deadline.")


@dataclass(frozen=True, slots=True)
class LLMDone:
    """Authoritative terminal metadata for a successful stream."""

    input_tokens: int | None
    output_tokens: int | None
    finish_reason: Literal["stop", "length"]

    def __post_init__(self) -> None:
        for value in (self.input_tokens, self.output_tokens):
            if value is None:
                continue

            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 0 <= value <= MAX_USAGE_TOKENS
            ):
                raise LLMBadResponse(
                    "Invalid language model token usage."
                )

        if self.finish_reason not in ("stop", "length"):
            raise LLMBadResponse(
                "Invalid language model finish reason."
            )


class ChatModel(Protocol):
    """A provider yields text deltas and exactly one terminal LLMDone.

    Closing an active iterator must release its stream resources.
    Provider failures must raise typed LLMError exceptions.
    """

    provider: str
    model: str

    def stream(
        self,
        request: LLMRequest,
    ) -> Iterator[str | LLMDone]:
        ...
