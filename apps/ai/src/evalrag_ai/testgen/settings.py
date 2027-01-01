"""Settings for the generator and critic models. Opt-in: the worker only claims `generate_testset` jobs when enabled."""
from __future__ import annotations

from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from evalrag_ai.agent.config import GenerationSettings, build_chat_model, _ENV_FILES
from evalrag_ai.core.config import SettingsError
from evalrag_ai.providers.llm import MAX_OUTPUT_TOKENS, MIN_OUTPUT_TOKENS, ChatModel


class TestgenSettings(BaseSettings):
    __test__ = False
    model_config = SettingsConfigDict(env_file=_ENV_FILES, env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True, case_sensitive=False)

    testgen_enabled: bool = False                     # explicit opt-in: these jobs spend model calls
    testgen_model: str | None = None                  # generator; default LLM_MODEL
    testgen_critic_model: str | None = None           # critic and support judge; default JUDGE_MODEL, then LLM_MODEL
    testgen_temperature: float = Field(default=0.4, ge=0, le=1, allow_inf_nan=False)   # generation diversity
    testgen_max_output_tokens: int = Field(default=1024, ge=MIN_OUTPUT_TOKENS, le=MAX_OUTPUT_TOKENS)
    testgen_critic_max_output_tokens: int = Field(default=768, ge=MIN_OUTPUT_TOKENS, le=MAX_OUTPUT_TOKENS)
    testgen_call_deadline_seconds: float = Field(default=90.0, ge=1, le=600, allow_inf_nan=False)
    testgen_max_consecutive_provider_failures: int = Field(default=5, ge=1, le=50)


def load_testgen_settings(**overrides: object) -> TestgenSettings:
    try:
        return TestgenSettings(**overrides)  # type: ignore[arg-type]
    except ValidationError as exc:
        names = sorted({str(e["loc"][0]).upper() for e in exc.errors() if e.get("loc")})
        raise SettingsError("Invalid test-set generation settings: " + ", ".join(names) + ".") from None


def build_models(gen: GenerationSettings, tg: TestgenSettings) -> tuple[ChatModel, ChatModel]:
    """(generator, critic). The critic defaults to the judge model so it can differ from the generator."""
    generator = tg.testgen_model or gen.llm_model
    critic = tg.testgen_critic_model or gen.judge_model or gen.llm_model
    return (
        build_chat_model(gen.model_copy(update={"llm_model": generator})),
        build_chat_model(gen.model_copy(update={"llm_model": critic})),
    )
