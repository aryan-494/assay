"""CLI configuration, output and failure handling."""

import json
from types import SimpleNamespace
from uuid import uuid4

import psycopg
import pytest
from pydantic import SecretStr

from evalrag_ai.agent import AnswerLimits
from evalrag_ai.agent import cli
from evalrag_ai.agent.types import (
    AnswerEvent,
    AnswerResult,
    AnswerStats,
)
from evalrag_ai.ingestion.errors import EmbeddingError


@pytest.fixture
def mocked(monkeypatch):
    run_id = uuid4()

    result = AnswerResult(
        run_id=run_id,
        answer="Refund within 30 days [1].",
        citations=(),
        refused=False,
        refusal_reason=None,
        truncated=False,
        invalid_markers=(),
        malformed_markers=0,
        stats=AnswerStats(run_recorded=True),
    )

    state = SimpleNamespace(
        events=[
            AnswerEvent(
                "token",
                run_id,
                text=result.answer,
                provisional=True,
            ),
            AnswerEvent("final", run_id, result=result),
        ],
        result=result,
        embedded=0,
        connected=0,
        closed=False,
        stream_closed=False,
        reranker=None,
        graph=False,
    )

    monkeypatch.setattr(cli, "setup_logging", lambda _: None)

    monkeypatch.setattr(
        cli,
        "load_settings",
        lambda: SimpleNamespace(
            database_url_worker=SecretStr("private-db-url")
        ),
    )

    monkeypatch.setattr(
        cli,
        "load_generation_settings",
        lambda: SimpleNamespace(
            to_answer_limits=lambda: AnswerLimits()
        ),
    )

    monkeypatch.setattr(
        cli, "build_chat_model", lambda _: object()
    )

    def embedder(_):
        state.embedded += 1
        return object()

    class Connection:
        def close(self):
            state.closed = True

    def connect(_):
        state.connected += 1
        return Connection()

    def reranker(model, **kwargs):
        state.reranker = (model, kwargs)
        return object()

    def hybrid(conn, embedder):
        return object()

    def adapter(retriever, **kwargs):
        state.retrieval = kwargs
        return object()

    def events(workspace, question, **kwargs):
        state.request = (workspace, question, kwargs)

        try:
            for event in state.events:
                if isinstance(event, BaseException):
                    raise event

                yield event
        finally:
            state.stream_closed = True

    class Pipeline:
        def __init__(self, conn, retriever, llm, *, limits):
            state.limits = limits

        def stream(self, *args, **kwargs):
            return events(*args, **kwargs)

    def graph(pipeline, *args, **kwargs):
        state.graph = True
        return events(*args, **kwargs)

    monkeypatch.setattr(cli, "build_embedding_provider", embedder)
    monkeypatch.setattr(cli, "connect", connect)
    monkeypatch.setattr(cli, "CrossEncoderReranker", reranker)
    monkeypatch.setattr(cli, "HybridRetriever", hybrid)
    monkeypatch.setattr(
        cli, "RerankingRetriever", lambda *a, **kw: object()
    )
    monkeypatch.setattr(cli, "HybridContextRetriever", adapter)
    monkeypatch.setattr(cli, "RerankContextRetriever", adapter)
    monkeypatch.setattr(cli, "AnswerPipeline", Pipeline)
    monkeypatch.setattr(cli, "stream_graph", graph)

    return state


def ask(*options):
    return cli.main([
        "ask", "--workspace", str(uuid4()),
        *options, "How do refunds work?",
    ])


def test_fts_json_requires_no_embedder(mocked, capsys):
    assert ask("--mode", "fts", "--json") == 0

    result = json.loads(capsys.readouterr().out)

    assert result["answer"] == mocked.result.answer
    assert mocked.embedded == 0
    assert mocked.reranker is None
    assert mocked.closed and mocked.stream_closed


def test_default_hybrid_and_request_options(mocked):
    config = uuid4()
    request_id = uuid4()

    assert ask(
        "--config", str(config),
        "--request-id", str(request_id),
        "-k", "3",
        "--candidates", "60",
    ) == 0

    assert mocked.embedded == 1
    assert mocked.retrieval["mode"] == "hybrid"
    assert mocked.retrieval["candidates"] == 60
    assert mocked.limits.top_k == 3
    assert mocked.request[2]["index_config_id"] == config
    assert mocked.request[2]["request_id"] == request_id
    assert not mocked.graph


def test_rerank_and_graph_options(mocked):
    assert ask(
        "--mode", "fts",
        "--rerank",
        "--pool", "75",
        "--rerank-model", "test-model",
        "--rerank-revision", "test-revision",
        "--rerank-offline",
        "--graph",
    ) == 0

    assert mocked.graph
    assert mocked.embedded == 0
    assert mocked.retrieval["pool"] == 75

    assert mocked.reranker == (
        "test-model",
        {
            "revision": "test-revision",
            "local_files_only": True,
        },
    )


def test_text_labels_provisional_and_final(mocked, capsys):
    assert ask() == 0

    output = capsys.readouterr().out

    assert "Provisional answer" in output
    assert "Final answer:" in output


def test_json_failure_never_prints_partial_answer(
    mocked, capsys
):
    mocked.events[-1] = AnswerEvent(
        "error",
        mocked.result.run_id,
        code="llm_timeout",
        message="private provider details",
    )

    assert ask("--json") == 2

    captured = capsys.readouterr()

    assert captured.out == ""
    assert "llm_timeout" in captured.err
    assert "private provider details" not in captured.err
    assert mocked.closed and mocked.stream_closed


def test_keyboard_interrupt_closes_everything(
    mocked, capsys
):
    mocked.events[-1] = KeyboardInterrupt()

    assert ask("--json") == 130

    captured = capsys.readouterr()

    assert captured.out == ""
    assert "Cancelled" in captured.err
    assert mocked.closed and mocked.stream_closed


@pytest.mark.parametrize("options", [
    ("--candidates", "0"),
    ("--candidates", "201"),
    ("--pool", "0"),
    ("--top-k", "0"),
    ("--top-k", "21"),
])
def test_invalid_limits_stop_before_connection(
    mocked, options
):
    assert ask(*options) != 0
    assert mocked.connected == 0


def test_connection_failure_is_redacted(
    mocked, monkeypatch, capsys
):
    def fail(_):
        raise psycopg.OperationalError("private-db-url")

    monkeypatch.setattr(cli, "connect", fail)

    assert ask("--json") == 2

    captured = capsys.readouterr()

    assert captured.out == ""
    assert "private-db-url" not in captured.err


def test_embedding_failure_is_redacted(
    mocked, monkeypatch, capsys
):
    def fail(_):
        raise EmbeddingError(
            "private provider credentials",
            retryable=True,
        )

    monkeypatch.setattr(
        cli, "build_embedding_provider", fail
    )

    assert ask() == 2

    assert "private provider credentials" not in (
        capsys.readouterr().err
    )

    assert mocked.connected == 0


def test_cleanup_failure_does_not_expose_details(
    mocked, monkeypatch, capsys
):
    class Connection:
        def close(self):
            raise psycopg.OperationalError(
                "private connection details"
            )

    monkeypatch.setattr(cli, "connect", lambda _: Connection())

    assert ask("--json") == 0

    captured = capsys.readouterr()

    assert json.loads(captured.out)["answer"]
    assert "cleanup failed" in captured.err
    assert "private connection details" not in captured.err
    assert mocked.stream_closed
