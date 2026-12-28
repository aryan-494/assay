"""`ask --verify` wiring, settings and safe telemetry metadata."""

import pytest

from evalrag_ai.agent import cli, runs
from evalrag_ai.agent.config import load_generation_settings
from evalrag_ai.agent.errors import RunPersistenceError
from evalrag_ai.agent.verification import VerifyLimits

from test_agent_cli import ask, mocked  # noqa: F401


class Spy:
    seen = {}

    def __init__(self, conn, retriever, llm, **kwargs):
        Spy.seen = dict(kwargs, generation_model=llm)

    def stream(self, *a, **k):
        return iter(())


def settings(**kw):
    return load_generation_settings(gemini_api_key="k", llm_model="gen", **kw)


def test_verify_is_off_by_default(mocked, monkeypatch):
    monkeypatch.setattr(cli, "AnswerPipeline", Spy)
    ask("--mode", "fts", "--json", "--agentic")

    assert "verify" not in Spy.seen
    assert "judge_llm" not in Spy.seen


def test_verify_requires_agentic(mocked, monkeypatch, capsys):
    monkeypatch.setattr(cli, "AnswerPipeline", Spy)
    code = ask("--mode", "fts", "--json", "--verify")

    assert code != 0
    assert "invalid_options" in capsys.readouterr().err


def test_verify_builds_limits_from_settings(mocked, monkeypatch):
    monkeypatch.setattr(cli, "AnswerPipeline", Spy)
    monkeypatch.setattr(
        cli, "load_generation_settings",
        lambda: settings(verify_max_regenerations=2),
    )
    ask("--mode", "fts", "--json", "--agentic", "--verify")

    assert isinstance(Spy.seen["verify"], VerifyLimits)
    assert Spy.seen["verify"].max_regenerations == 2
    assert "judge_llm" not in Spy.seen


def test_separate_judge_model_is_built(mocked, monkeypatch):
    built = []

    def build_model(config):
        model = object()
        built.append((config.llm_model, model))
        return model

    monkeypatch.setattr(cli, "AnswerPipeline", Spy)
    monkeypatch.setattr(cli, "build_chat_model", build_model)
    monkeypatch.setattr(
        cli, "load_generation_settings",
        lambda: settings(judge_model="judge"),
    )
    ask("--mode", "fts", "--json", "--agentic", "--verify")

    assert [name for name, _ in built] == ["gen", "judge"]
    assert Spy.seen["judge_llm"] is built[1][1]


def test_settings_defaults_and_validation():
    s = settings()
    assert s.judge_model is None
    assert s.verify_max_regenerations == 1
    assert s.to_verify_limits().max_regenerations == 1

    for bad in (-1, 3, True, 1.5, "x"):
        with pytest.raises(Exception):
            settings(verify_max_regenerations=bad)


@pytest.mark.parametrize("bad", [-1, 3, True, 1.5, "1", None])
def test_verify_limits_reject_invalid_regenerations(bad):
    with pytest.raises(Exception):
        VerifyLimits(max_regenerations=bad)


def test_safe_metadata_accepts_counters_and_tokens():
    assert runs.safe_metadata(
        {"verdict": "supported", "units": 3, "tokens_known": True}
    ) == {"verdict": "supported", "units": 3, "tokens_known": True}
    assert runs.safe_metadata(None) is None


@pytest.mark.parametrize("bad", [
    {"a": "two words"},
    {"a": "What is the refund policy?"},
    {"a": "x" * 49},
    {"A": 1},
    {"1a": 1},
    {"a": 1.5},
    {"a": [1]},
    {"a": None},
    {"a": 2**40},
    {f"k{i}": 1 for i in range(25)},
    "text",
    {1: 1},
])
def test_safe_metadata_rejects_content(bad):
    with pytest.raises(RunPersistenceError):
        runs.safe_metadata(bad)


def test_invalid_verify_options_stop_before_initialization(monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid options must not initialize providers or database")

    for name in (
        "load_settings",
        "load_generation_settings",
        "build_chat_model",
        "connect",
    ):
        monkeypatch.setattr(cli, name, unexpected)

    assert ask("--mode", "fts", "--verify") == 2
    assert "invalid_options" in capsys.readouterr().err
