"""Answer CLI against real PostgreSQL retrieval."""

import json
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from evalrag_ai.agent import AnswerLimits, cli
from evalrag_ai.agent.runs import run_id_for
from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.providers.llm import LLMUnavailable
from helpers.hybrid_corpus import MODEL, corpus
from helpers.rerankers import OverlapReranker
from helpers.scripted_chat import ScriptedChat
from helpers.semantic import ConceptEmbeddings

pytestmark = pytest.mark.integration

QUESTION = "Why did the payment gateway time out?"


@pytest.fixture
def command(monkeypatch, settings):
    connections = []
    actual_connect = cli.connect

    def connect(url):
        conn = actual_connect(url)
        connections.append(conn)
        return conn

    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "connect", connect)

    monkeypatch.setattr(
        cli,
        "load_generation_settings",
        lambda: SimpleNamespace(
            to_answer_limits=lambda: AnswerLimits()
        ),
    )

    monkeypatch.setattr(
        cli,
        "build_embedding_provider",
        lambda _: ConceptEmbeddings(MODEL),
    )

    monkeypatch.setattr(
        cli,
        "CrossEncoderReranker",
        lambda *args, **kwargs: OverlapReranker(),
    )

    def invoke(workspace, llm, *options):
        monkeypatch.setattr(
            cli, "build_chat_model", lambda _: llm
        )

        return cli.main([
            "ask",
            "--workspace", str(workspace),
            "--json",
            *options,
            QUESTION,
        ])

    return invoke, connections


@pytest.mark.parametrize("mode", ["vector", "fts", "hybrid"])
@pytest.mark.parametrize("rerank", [False, True])
def test_cli_generates_cited_answers(
    corpus, worker_conn, command, capsys, mode, rerank
):
    invoke, connections = command

    llm = ScriptedChat.answer(
        "The payment gateway timed out [1]."
    )

    options = [
        "--mode", mode,
        "--config", str(corpus.cfg),
        "-k", "3",
    ]

    if rerank:
        options.append("--rerank")

    assert invoke(corpus.ws, llm, *options) == 0

    result = json.loads(capsys.readouterr().out)

    assert not result["refused"]
    assert result["stats"]["run_recorded"]
    assert len(result["citations"]) == 1
    assert len(llm.requests) == 1

    run_id = UUID(result["run_id"])
    chunk_id = UUID(result["citations"][0]["chunk_id"])

    with tenant_tx(worker_conn, corpus.ws):
        run = worker_conn.execute(
            "SELECT * FROM query_runs WHERE id = %s",
            (run_id,),
        ).fetchone()

        chunk = worker_conn.execute(
            "SELECT * FROM chunks WHERE id = %s",
            (chunk_id,),
        ).fetchone()

        calls = worker_conn.execute(
            "SELECT * FROM llm_calls WHERE run_id = %s",
            (run_id,),
        ).fetchall()

    assert run["status"] == "succeeded"
    assert run["index_config_id"] == corpus.cfg
    assert run["pipeline_config"]["retrieval"]["mode"] == mode
    assert run["pipeline_config"]["retrieval"]["rerank"] == rerank

    assert chunk is not None
    assert chunk["workspace_id"] == corpus.ws
    assert chunk["index_config_id"] == corpus.cfg
    assert len(calls) == 1
    assert all(conn.closed for conn in connections)


def test_cli_provider_failure_records_failed_run(
    corpus, worker_conn, command, capsys
):
    invoke, connections = command

    request_id = uuid4()

    llm = ScriptedChat(
        "Partial answer [1].",
        LLMUnavailable("private upstream response"),
    )

    assert invoke(
        corpus.ws,
        llm,
        "--mode", "fts",
        "--request-id", str(request_id),
    ) == 2

    captured = capsys.readouterr()

    assert captured.out == ""
    assert "private upstream response" not in captured.err

    run_id = run_id_for(corpus.ws, request_id)

    with tenant_tx(worker_conn, corpus.ws):
        run = worker_conn.execute(
            "SELECT * FROM query_runs WHERE id = %s",
            (run_id,),
        ).fetchone()

        calls = worker_conn.execute(
            "SELECT * FROM llm_calls WHERE run_id = %s",
            (run_id,),
        ).fetchall()

    assert run["status"] == "failed"
    assert run["answer"] is None
    assert len(calls) == 1

    assert llm.closed == 1
    assert all(conn.closed for conn in connections)


def test_cli_duplicate_request_does_not_generate_again(
    corpus, command, capsys
):
    invoke, connections = command

    request_id = uuid4()
    llm = ScriptedChat.answer("Payment timeout [1].")

    options = (
        "--mode", "fts",
        "--request-id", str(request_id),
    )

    assert invoke(corpus.ws, llm, *options) == 0
    capsys.readouterr()

    assert invoke(corpus.ws, llm, *options) == 2

    captured = capsys.readouterr()

    assert captured.out == ""
    assert len(llm.requests) == 1
    assert all(conn.closed for conn in connections)
