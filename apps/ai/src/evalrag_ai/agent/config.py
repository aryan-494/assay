"""Generation settings, independent of ingestion-worker configuration."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import (
    AliasChoices,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from evalrag_ai.agent.agentic_limits import AgenticLimits
from evalrag_ai.agent.verification import VerifyLimits
from evalrag_ai.agent.limits import (
    AnswerLimits,
    MAX_CONTEXT_CHARS,
    MAX_GENERATION_TOP_K,
    MAX_PASSAGE_CHARS,
)
from evalrag_ai.core.config import SettingsError
from evalrag_ai.providers.gemini_chat import GeminiChat
from evalrag_ai.providers.llm import (
    LLMConfigError,
    MIN_OUTPUT_TOKENS,
    MAX_OUTPUT_TOKENS,
)


_AI_DIR = Path(__file__).resolve().parents[3]

_ENV_FILES = (
    _AI_DIR.parents[1] / ".env",
    _AI_DIR.parent / "api" / ".env",
    _AI_DIR / ".env",
)


class GenerationSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_ENV_FILES,
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
        case_sensitive=False,
        populate_by_name=True,
    )

    llm_provider: Literal["gemini"] = "gemini"

    llm_model: str = Field(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$",
    )

    gemini_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
        ),
    )

    llm_max_output_tokens: int = Field(
        default=1024,
        ge=MIN_OUTPUT_TOKENS,
        le=MAX_OUTPUT_TOKENS,
    )

    llm_temperature: float = Field(
        default=0.2,
        ge=0,
        le=1,
        allow_inf_nan=False,
    )

    llm_connect_timeout_seconds: float = Field(
        default=10.0, ge=0.001, le=600,
        allow_inf_nan=False,
    )

    llm_read_timeout_seconds: float = Field(
        default=30.0, ge=0.001, le=600,
        allow_inf_nan=False,
    )

    llm_total_timeout_seconds: float = Field(
        default=60.0, ge=0.001, le=600,
        allow_inf_nan=False,
    )

    llm_max_attempts: int = Field(
        default=3, ge=1, le=6,
    )

    answer_deadline_seconds: float = Field(
        default=60.0, ge=0.001, le=600,
        allow_inf_nan=False,
    )

    answer_top_k: int = Field(
        default=5, ge=1, le=MAX_GENERATION_TOP_K,
    )

    answer_max_passage_chars: int = Field(
        default=4000, ge=1, le=MAX_PASSAGE_CHARS,
    )

    answer_max_context_chars: int = Field(
        default=24000, ge=256, le=MAX_CONTEXT_CHARS,
    )

    # Agentic flow (opt-in). Blueprint default: two retries.
    agent_utility_model: str | None = Field(
        default=None, min_length=1, max_length=200,
    )

    agent_max_retrieval_retries: int = Field(
        default=2, ge=0, le=3,
    )

    agent_max_llm_calls: int = Field(
        default=12, ge=3, le=32,
    )

    agent_min_relevant: int = Field(
        default=1, ge=1, le=10,
    )

    # Verification (opt-in via `ask --verify`). JUDGE_MODEL follows
    # the blueprint; unset means "use the utility model".
    judge_model: str | None = Field(
        default=None, min_length=1, max_length=200,
    )

    verify_max_regenerations: int = Field(
        default=1, ge=0, le=2,
    )

    @field_validator("llm_provider", mode="before")
    @classmethod
    def normalize_provider(cls, value):
        if isinstance(value, str):
            return value.strip().lower()

        return value

    @field_validator(
        "llm_max_output_tokens",
        "llm_max_attempts",
        "answer_top_k",
        "answer_max_passage_chars",
        "answer_max_context_chars",
        "agent_max_retrieval_retries",
        "agent_max_llm_calls",
        "agent_min_relevant",
        "verify_max_regenerations",
        mode="before",
    )
    @classmethod
    def validate_integer(cls, value):
        if isinstance(value, str):
            value = value.strip()

            if not re.fullmatch(r"[0-9]{1,9}", value):
                raise ValueError("Expected an integer.")

            return value

        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("Expected an integer.")

        return value

    @field_validator(
        "llm_temperature",
        "llm_connect_timeout_seconds",
        "llm_read_timeout_seconds",
        "llm_total_timeout_seconds",
        "answer_deadline_seconds",
        mode="before",
    )
    @classmethod
    def validate_number(cls, value):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float, str))
        ):
            raise ValueError("Expected a number.")

        return value

    def to_agentic_limits(self) -> AgenticLimits:
        return AgenticLimits(
            max_retrieval_retries=self.agent_max_retrieval_retries,
            max_llm_calls=self.agent_max_llm_calls,
            min_relevant=self.agent_min_relevant,
        )

    def to_verify_limits(self) -> VerifyLimits:
        return VerifyLimits(
            max_regenerations=self.verify_max_regenerations,
        )

    def to_answer_limits(self) -> AnswerLimits:
        return AnswerLimits(
            top_k=self.answer_top_k,
            max_output_tokens=self.llm_max_output_tokens,
            temperature=self.llm_temperature,
            deadline_seconds=self.answer_deadline_seconds,
            max_passage_chars=self.answer_max_passage_chars,
            max_context_chars=self.answer_max_context_chars,
        )


def load_generation_settings(
    **overrides,
) -> GenerationSettings:
    try:
        return GenerationSettings(**overrides)

    except ValidationError as exc:
        names = sorted({
            str(error["loc"][0]).upper()
            for error in exc.errors()
            if error.get("loc")
        })

        raise SettingsError(
            "Invalid or missing generation settings: "
            + ", ".join(names)
            + "."
        ) from None


def build_chat_model(
    settings: GenerationSettings,
) -> GeminiChat:
    if settings.gemini_api_key is None:
        raise LLMConfigError(
            "GEMINI_API_KEY is not configured."
        )

    return GeminiChat(
        settings.gemini_api_key.get_secret_value(),
        settings.llm_model,
        max_attempts=settings.llm_max_attempts,
        connect_timeout=settings.llm_connect_timeout_seconds,
        read_timeout=settings.llm_read_timeout_seconds,
        total_timeout=settings.llm_total_timeout_seconds,
    )
