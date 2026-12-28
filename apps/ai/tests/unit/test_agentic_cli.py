"""`ask --agentic` wiring, reusing the Day 10 CLI test fixture."""

import pytest

from evalrag_ai.agent import cli
from evalrag_ai.agent.agentic_limits import AgenticLimits

from test_agent_cli import ask, mocked  # noqa: F401


def test_default_does_not_pass_agentic(mocked, monkeypatch):
    seen = {}

    class Pipeline:
        def __init__(self, conn, retriever, llm, **kwargs):
            seen.update(kwargs)

        def stream(self, *a, **k):
            return iter(())

    monkeypatch.setattr(cli, "AnswerPipeline", Pipeline)
    ask("--mode", "fts", "--json")

    assert "agentic" not in seen


def test_agentic_flag_builds_limits(mocked, monkeypatch):
    seen = {}

    class Pipeline:
        def __init__(self, conn, retriever, llm, **kwargs):
            seen.update(kwargs)

        def stream(self, *a, **k):
            return iter(())

    from types import SimpleNamespace
    from evalrag_ai.agent.limits import AnswerLimits

    monkeypatch.setattr(cli, "AnswerPipeline", Pipeline)
    monkeypatch.setattr(
        cli,
        "load_generation_settings",
        lambda: SimpleNamespace(
            to_answer_limits=lambda: AnswerLimits(),
            to_agentic_limits=lambda: AgenticLimits(
                max_retrieval_retries=1
            ),
            agent_utility_model=None,
        ),
    )
    ask("--mode", "fts", "--json", "--agentic")

    assert isinstance(seen["agentic"], AgenticLimits)
    assert seen["agentic"].max_retrieval_retries == 1
    assert "utility_llm" not in seen


def test_separate_utility_model_is_used(mocked, monkeypatch):
    from evalrag_ai.agent.config import load_generation_settings

    settings = load_generation_settings(
        gemini_api_key="k",
        llm_model="generator",
        agent_utility_model="utility",
    )

    built = []
    seen = {}

    def build_model(config):
        model = object()
        built.append((config.llm_model, model))
        return model

    class Pipeline:
        def __init__(self, conn, retriever, llm, **kwargs):
            seen.update(kwargs)
            seen["generation_model"] = llm

        def stream(self, *a, **k):
            return iter(())

    monkeypatch.setattr(cli, "load_generation_settings", lambda: settings)
    monkeypatch.setattr(cli, "build_chat_model", build_model)
    monkeypatch.setattr(cli, "AnswerPipeline", Pipeline)

    ask("--mode", "fts", "--json", "--agentic")

    assert [name for name, _ in built] == ["generator", "utility"]
    assert seen["generation_model"] is built[0][1]
    assert seen["utility_llm"] is built[1][1]
