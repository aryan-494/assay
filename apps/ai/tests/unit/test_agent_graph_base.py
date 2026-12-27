"""LangGraph must remain optional."""

import builtins
import subprocess
import sys

import pytest

from evalrag_ai.agent.errors import AnswerError
from evalrag_ai.agent.graph import stream_graph


def test_graph_module_imports_lazily():
    code = """
import sys
from evalrag_ai.agent.graph import stream_graph
assert "langgraph" not in sys.modules
assert "langsmith" not in sys.modules
"""

    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
    )


def test_missing_dependency_does_not_start_run(monkeypatch):
    original = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.startswith("langgraph"):
            raise ImportError("Simulated missing dependency")

        return original(name, *args, **kwargs)

    monkeypatch.setattr(
        builtins, "__import__", guarded_import
    )

    class Pipeline:
        def new_run(self, *args, **kwargs):
            pytest.fail("No run should have been created")

    with pytest.raises(AnswerError, match="LangGraph"):
        next(stream_graph(Pipeline(), None, "question"))
