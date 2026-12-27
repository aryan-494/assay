"""Failure handling and lifecycle guarantees for answer generation."""

from uuid import uuid4

import pytest

from evalrag_ai.agent import AnswerLimits, AnswerPipeline
from evalrag_ai.agent import runs
from evalrag_ai.agent.errors import (
    RunAlreadyExists,
    RunPersistenceError,
)
from evalrag_ai.agent.retrievers import HybridContextRetriever
from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.providers.llm import LLMDone, LLMUnavailable
from evalrag_ai.retrieval.hybrid import HybridRetriever
from helpers.hybrid_corpus import MODEL, corpus
from helpers.semantic import ConceptEmbeddings
from helpers.scripted_chat import ScriptedChat

pytestmark = pytest.mark.integration

QUESTION = "Why did the payment gateway time out?"


def pipeline(conn, llm, **kwargs):
    retriever = HybridContextRetriever(
        HybridRetriever(conn, ConceptEmbeddings(MODEL))
    )
    return AnswerPipeline(conn, retriever, llm, **kwargs)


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


def terminal_error(events):
    terminal = [
        event for event in events
        if event.kind in ("final", "error")
    ]

    assert len(terminal) == 1
    assert terminal[0].kind == "error"

    return terminal[0]


def test_provider_failure_after_partial_output(
    corpus, worker_conn
):
    llm = ScriptedChat(
        "Partial answer [1].",
        LLMUnavailable("private provider details"),
    )

    events = list(
        pipeline(worker_conn, llm).stream(
            corpus.ws, QUESTION
        )
    )

    error = terminal_error(events)

    assert "private provider details" not in error.message
    assert llm.closed == 1

    run, calls = records(
        worker_conn, corpus.ws, error.run_id
    )

    assert run["status"] == "failed"
    assert run["answer"] is None
    assert len(calls) == 1


@pytest.mark.parametrize("items", [
    ("Answer [1].",),
    (
        "Answer [1].",
        LLMDone(100, 20, "stop"),
        LLMDone(100, 20, "stop"),
    ),
    (
        "Answer [1].",
        LLMDone(100, 20, "stop"),
        "Unexpected extra text",
    ),
    (123,),
])
def test_malformed_stream_never_succeeds(
    corpus, worker_conn, items
):
    llm = ScriptedChat(*items)

    error = terminal_error(list(
        pipeline(worker_conn, llm).stream(
            corpus.ws, QUESTION
        )
    ))

    run, calls = records(
        worker_conn, corpus.ws, error.run_id
    )

    assert run["status"] == "failed"
    assert run["answer"] is None
    assert len(calls) == 1
    assert llm.closed == 1


def test_cancel_during_streaming(corpus, worker_conn):
    llm = ScriptedChat.answer(
        "Partial answer [1].",
        "Remaining text.",
    )

    p = pipeline(worker_conn, llm)
    stream = p.stream(corpus.ws, QUESTION)

    try:
        event = next(
            event for event in stream
            if event.kind == "token"
        )
    finally:
        stream.close()

    run, calls = records(
        worker_conn, corpus.ws, event.run_id
    )

    assert run["status"] == "failed"
    assert run["error"] == "cancelled"
    assert run["answer"] is None
    assert llm.closed == 1
    assert len(calls) == 1

    # Cancellation must release the pipeline for reuse.
    result = p.answer(corpus.ws, QUESTION)
    assert not result.refused


def test_cancel_before_generation(corpus, worker_conn):
    llm = ScriptedChat.answer("Answer [1].")

    stream = pipeline(worker_conn, llm).stream(
        corpus.ws, QUESTION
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


def test_duplicate_request_is_rejected(corpus, worker_conn):
    llm = ScriptedChat.answer("Answer [1].")
    p = pipeline(worker_conn, llm)
    request_id = uuid4()

    first = p.answer(
        corpus.ws, QUESTION, request_id=request_id
    )

    with pytest.raises(RunAlreadyExists):
        p.answer(
            corpus.ws, QUESTION, request_id=request_id
        )

    assert len(llm.requests) == 1

    run, calls = records(
        worker_conn, corpus.ws, first.run_id
    )

    assert run["status"] == "succeeded"
    assert len(calls) == 1


def test_generation_deadline_is_enforced(
    corpus, worker_conn
):
    now = [100.0]

    def advance_clock(_):
        now[0] += 10

    llm = ScriptedChat(
        "Answer [1].",
        LLMDone(100, 20, "stop"),
        on_item=advance_clock,
    )

    p = pipeline(
        worker_conn,
        llm,
        limits=AnswerLimits(deadline_seconds=1),
        clock=lambda: now[0],
    )

    error = terminal_error(list(
        p.stream(corpus.ws, QUESTION)
    ))

    assert error.code == "llm_timeout"

    run, _ = records(
        worker_conn, corpus.ws, error.run_id
    )

    assert run["status"] == "failed"
    assert llm.closed == 1


def test_failed_finalization_never_reports_success(
    corpus, worker_conn, monkeypatch
):
    original = runs.finish_run
    attempts = []

    def fail_once(*args, **kwargs):
        attempts.append(kwargs["status"])

        if len(attempts) == 1:
            raise RunPersistenceError(
                "private database details"
            )

        return original(*args, **kwargs)

    monkeypatch.setattr(runs, "finish_run", fail_once)

    error = terminal_error(list(
        pipeline(
            worker_conn,
            ScriptedChat.answer("Answer [1]."),
        ).stream(corpus.ws, QUESTION)
    ))

    assert "private database details" not in error.message
    assert attempts == ["succeeded", "failed"]

    run, calls = records(
        worker_conn, corpus.ws, error.run_id
    )

    assert run["status"] == "failed"
    assert run["answer"] is None
    assert len(calls) == 1
