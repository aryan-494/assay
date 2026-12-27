from unittest.mock import Mock

import pytest

from evalrag_ai.agent import config
from evalrag_ai.agent.limits import AnswerLimits
from evalrag_ai.core.config import SettingsError
from evalrag_ai.providers.llm import LLMConfigError
from evalrag_ai.retrieval.errors import InvalidQuery


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for field in config.GenerationSettings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
        monkeypatch.delenv(field.lower(), raising=False)

    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)


def settings(**kwargs):
    return config.load_generation_settings(
        _env_file=None,
        **{"llm_model": "gemini-test", **kwargs},
    )


def test_default_limits():
    limits = settings().to_answer_limits()

    assert limits == AnswerLimits()


def test_missing_model_is_rejected():
    with pytest.raises(SettingsError, match="LLM_MODEL"):
        config.load_generation_settings(_env_file=None)


def test_provider_name_is_normalized():
    assert settings(llm_provider=" Gemini ").llm_provider == "gemini"


def test_unknown_provider_is_rejected():
    with pytest.raises(SettingsError, match="LLM_PROVIDER"):
        settings(llm_provider="unsupported")


def test_api_key_is_redacted():
    s = settings(gemini_api_key="private-secret")

    assert "private-secret" not in repr(s)
    assert "private-secret" not in str(s)


@pytest.mark.parametrize("variable", [
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
])
def test_key_environment_aliases(monkeypatch, variable):
    monkeypatch.setenv(variable, "test-secret")

    assert settings().gemini_api_key.get_secret_value() == (
        "test-secret"
    )


def test_gemini_key_takes_precedence(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret")
    monkeypatch.setenv("GOOGLE_API_KEY", "google-secret")

    assert settings().gemini_api_key.get_secret_value() == (
        "gemini-secret"
    )


def test_environment_values_are_parsed(monkeypatch):
    monkeypatch.setenv("ANSWER_TOP_K", "8")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.4")
    monkeypatch.setenv("LLM_TOTAL_TIMEOUT_SECONDS", "90")

    s = settings()

    assert s.answer_top_k == 8
    assert s.llm_temperature == 0.4
    assert s.llm_total_timeout_seconds == 90


@pytest.mark.parametrize("overrides", [
    {"answer_top_k": True},
    {"answer_top_k": 3.0},
    {"answer_top_k": "3.0"},
    {"answer_top_k": 21},
    {"answer_top_k": 0},
    {"llm_max_output_tokens": 8193},
    {"llm_max_attempts": 7},
    {"llm_temperature": float("nan")},
    {"llm_temperature": True},
    {"llm_temperature": 1.1},
    {"llm_read_timeout_seconds": 0},
    {"llm_total_timeout_seconds": float("inf")},
    {"answer_deadline_seconds": 601},
    {"answer_max_passage_chars": 16001},
    {"answer_max_context_chars": 64001},
    {"llm_model": "../bad-model"},
])
def test_invalid_settings_are_rejected(overrides):
    with pytest.raises(SettingsError):
        settings(**overrides)


def test_validation_error_does_not_echo_secret():
    with pytest.raises(SettingsError) as exc:
        settings(
            gemini_api_key="private-api-key",
            llm_model="private-invalid/model",
        )

    message = str(exc.value)

    assert "LLM_MODEL" in message
    assert "private-api-key" not in message
    assert "private-invalid/model" not in message


def test_model_requires_key():
    with pytest.raises(LLMConfigError):
        config.build_chat_model(settings())


def test_model_factory_receives_transport_configuration(
    monkeypatch,
):
    factory = Mock()

    monkeypatch.setattr(config, "GeminiChat", factory)

    s = settings(
        gemini_api_key="test-key",
        llm_max_attempts=2,
        llm_connect_timeout_seconds=5,
        llm_read_timeout_seconds=20,
        llm_total_timeout_seconds=45,
    )

    config.build_chat_model(s)

    factory.assert_called_once_with(
        "test-key",
        "gemini-test",
        max_attempts=2,
        connect_timeout=5.0,
        read_timeout=20.0,
        total_timeout=45.0,
    )


@pytest.mark.parametrize("overrides", [
    {"top_k": 0},
    {"top_k": True},
    {"top_k": 5.0},
    {"top_k": 21},
    {"max_output_tokens": 8193},
    {"max_output_tokens": False},
    {"temperature": float("inf")},
    {"temperature": True},
    {"deadline_seconds": 0},
    {"deadline_seconds": float("nan")},
    {"max_passage_chars": 16001},
    {"max_context_chars": 64001},
    {"max_context_chars": 255},
])
def test_direct_limits_cannot_bypass_validation(overrides):
    with pytest.raises(InvalidQuery):
        AnswerLimits(**overrides)
