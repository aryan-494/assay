"""Opt-in PostgreSQL integration tests using real LangGraph."""

import langgraph
import pytest

from psycopg import pq

from evalrag_ai.agent import AnswerPipeline
from evalrag_ai.agent.graph import answer_graph, stream_graph
from evalrag_ai.agent.errors import RunAlreadyExists
from evalrag_ai.agent.retrievers import HybridContextRetriever
from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.providers.llm import LLMUnavailable
from evalrag_ai.retrieval.hybrid import HybridRetriever
from helpers.hybrid_corpus import corpus
from helpers.scripted_chat import ScriptedChat

from uuid import uuid4

pytestmark = pytest.mark.integration

QUESTION = "payment gateway timeout"


def pipeline(conn, llm):
    return AnswerPipeline(
        conn,
        HybridContextRetriever(
            HybridRetriever(conn, None),
            mode="fts",
        ),
        llm,
    )


def records(conn, workspace, run_id):
    with tenant_tx(conn, workspace):
        run = conn.execute(
            "SELECT * FROM query_runs WHERE id = %s",
            (run_id,),
        ).fetchone()

        calls = conn.execute(
            "SELECT * FROM llm_calls WHERE run_id = %s",
            (run_id,),
        ).fetchall()

    return run, calls


def test_graph_matches_plain_pipeline(corpus, worker_conn):
    p = pipeline(
        worker_conn,
        ScriptedChat.answer("Payment timeout [1]."),
    )

    plain = p.answer(corpus.ws, QUESTION)
    graph = answer_graph(p, corpus.ws, QUESTION)

    assert not plain.refused
    assert graph.answer == plain.answer
    assert graph.citations == plain.citations
    assert graph.run_id != plain.run_id
    assert graph.stats.run_recorded


def test_graph_streams_before_generation_finishes(
    corpus, worker_conn
):
    llm = ScriptedChat.answer(
        "Payment timeout [1].",
        " Additional information.",
    )

    stream = stream_graph(
        pipeline(worker_conn, llm),
        corpus.ws,
        QUESTION,
    )

    try:
        first = next(
            event for event in stream
            if event.kind == "token"
        )

        assert first.provisional
        assert llm.closed == 0

        assert worker_conn.info.transaction_status == (
            pq.TransactionStatus.IDLE
        )

        run, calls = records(
            worker_conn, corpus.ws, first.run_id
        )

        assert run["status"] == "running"
        assert calls == []

        remaining = list(stream)

    finally:
        stream.close()

    finals = [
        event for event in remaining
        if event.kind == "final"
    ]

    assert len(finals) == 1

    tokens = [first.text] + [
        event.text for event in remaining
        if event.kind == "token"
    ]

    assert "".join(tokens) == finals[0].result.answer
    assert llm.closed == 1


def test_graph_cancellation_during_generation(
    corpus, worker_conn
):
    llm = ScriptedChat.answer(
        "Partial answer [1].",
        "More text.",
    )

    p = pipeline(worker_conn, llm)
    stream = stream_graph(p, corpus.ws, QUESTION)

    try:
        event = next(
            event for event in stream
            if event.kind == "token"
        )

        assert llm.closed == 0

    finally:
        stream.close()

    run, calls = records(
        worker_conn, corpus.ws, event.run_id
    )

    assert run["status"] == "failed"
    assert run["error"] == "cancelled"
    assert run["answer"] is None
    assert len(calls) == 1
    assert llm.closed == 1

    assert not answer_graph(
        p, corpus.ws, QUESTION
    ).refused


def test_graph_cancellation_before_generation(
    corpus, worker_conn
):
    llm = ScriptedChat.answer("Answer [1].")

    stream = stream_graph(
        pipeline(worker_conn, llm),
        corpus.ws,
        QUESTION,
    )

    try:
        event = next(stream)
    finally:
        stream.close()

    run, calls = records(
        worker_conn, corpus.ws, event.run_id
    )

    assert run["status"] == "failed"
    assert run["error"] == "cancelled"
    assert llm.requests == []
    assert calls == []


def test_graph_failure_never_reports_success(
    corpus, worker_conn
):
    llm = ScriptedChat(
        "Partial answer [1].",
        LLMUnavailable("private provider details"),
    )

    events = list(stream_graph(
        pipeline(worker_conn, llm),
        corpus.ws,
        QUESTION,
    ))

    terminal = [
        event for event in events
        if event.kind in ("final", "error")
    ]

    assert len(terminal) == 1
    assert terminal[0].kind == "error"
    assert "private provider details" not in terminal[0].message

    run, calls = records(
        worker_conn, corpus.ws, terminal[0].run_id
    )

    assert run["status"] == "failed"
    assert len(calls) == 1


def test_graph_empty_workspace_skips_generation(
    worker_conn, seed
):
    tenant = seed.tenant()
    llm = ScriptedChat.answer("Must not run [1].")

    result = answer_graph(
        pipeline(worker_conn, llm),
        tenant.ws,
        QUESTION,
    )

    assert result.refused
    assert llm.requests == []

    run, calls = records(
        worker_conn, tenant.ws, result.run_id
    )

    assert run["status"] == "succeeded"
    assert run["refused"]
    assert calls == []


def test_graph_duplicate_request_is_rejected(
    corpus, worker_conn
):
    llm = ScriptedChat.answer("Payment timeout [1].")

    p = pipeline(worker_conn, llm)
    request_id = uuid4()

    answer_graph(
        p, corpus.ws, QUESTION, request_id=request_id
    )

    with pytest.raises(RunAlreadyExists):
        answer_graph(
            p, corpus.ws, QUESTION, request_id=request_id
        )

    assert len(llm.requests) == 1


def test_graph_disables_external_tracing(
    corpus, worker_conn, monkeypatch
):
    import langsmith
    from langsmith.run_helpers import get_tracing_context
    from evalrag_ai.providers.llm import LLMDone

    original = langsmith.tracing_context
    settings = []
    observed = []

    def tracing_context(*args, **kwargs):
        settings.append(kwargs.get("enabled"))
        return original(*args, **kwargs)

    monkeypatch.setattr(
        langsmith, "tracing_context", tracing_context
    )

    def inspect_context(_):
        observed.append(
            get_tracing_context().get("enabled")
        )

    llm = ScriptedChat(
        "Payment timeout [1].",
        LLMDone(100, 20, "stop"),
        on_item=inspect_context,
    )

    result = answer_graph(
        pipeline(worker_conn, llm),
        corpus.ws,
        QUESTION,
    )

    assert not result.refused
    assert settings == [False]
    assert observed == [False, False]
