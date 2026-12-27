"""End-to-end cited answer generation using PostgreSQL."""

import json

import pytest
from psycopg import pq

from evalrag_ai.agent import AnswerPipeline
from evalrag_ai.agent.retrievers import HybridContextRetriever
from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.retrieval.hybrid import HybridRetriever
from helpers.hybrid_corpus import MODEL, PROVIDER, corpus
from helpers.semantic import ConceptEmbeddings
from helpers.scripted_chat import ScriptedChat

pytestmark = pytest.mark.integration

QUESTION = "Why did the payment gateway time out?"


def pipeline(conn, llm, **kwargs):
    retriever = HybridContextRetriever(
        HybridRetriever(conn, ConceptEmbeddings(MODEL))
    )

    return AnswerPipeline(conn, retriever, llm, **kwargs)


def test_streamed_answer_and_citations(corpus, worker_conn):
    llm = ScriptedChat.answer(
        "The payment gateway timed out ",
        "[",
        "1",
        "].",
    )

    events = list(
        pipeline(worker_conn, llm).stream(
            corpus.ws,
            QUESTION,
            index_config_id=corpus.cfg,
        )
    )

    terminal = [
        event for event in events
        if event.kind in ("final", "error")
    ]

    assert len(terminal) == 1
    assert terminal[0].kind == "final"

    result = terminal[0].result

    assert not result.refused
    assert len(result.citations) == 1
    assert result.citations[0].ordinal == 1

    tokens = [
        event.text for event in events
        if event.kind == "token"
    ]

    assert "".join(tokens) == result.answer

    assert all(
        event.provisional for event in events
        if event.kind == "token"
    )

    context = json.loads(llm.requests[0].user)["context"]

    assert result.citations[0].snippet
    assert result.citations[0].snippet in (
        " ".join(context[0]["text"].split())
    )

    assert llm.closed == 1
    assert result.stats.run_recorded


def test_success_persists_run_and_generation_call(
    corpus, worker_conn
):
    result = pipeline(
        worker_conn,
        ScriptedChat.answer("Payment timeout [1]."),
    ).answer(corpus.ws, QUESTION)

    with tenant_tx(worker_conn, corpus.ws):
        run = worker_conn.execute(
            "SELECT * FROM query_runs WHERE id = %s",
            (result.run_id,),
        ).fetchone()

        calls = worker_conn.execute(
            "SELECT * FROM llm_calls WHERE run_id = %s",
            (result.run_id,),
        ).fetchall()

    assert run["status"] == "succeeded"
    assert run["answer"] == result.answer
    assert run["grounded"] is None

    assert len(calls) == 1
    assert calls[0]["purpose"] == "generate"
    assert calls[0]["input_tokens"] == 100
    assert calls[0]["output_tokens"] == 20
    assert not calls[0]["price_known"]


def test_no_database_transaction_during_generation(
    corpus, worker_conn
):
    from evalrag_ai.providers.llm import LLMDone

    def check(_):
        assert worker_conn.info.transaction_status == (
            pq.TransactionStatus.IDLE
        )

    llm = ScriptedChat(
        "Payment timeout [1].",
        LLMDone(100, 20, "stop"),
        on_item=check,
    )

    result = pipeline(worker_conn, llm).answer(
        corpus.ws, QUESTION
    )

    assert not result.refused


def test_invalid_citations_are_removed(corpus, worker_conn):
    result = pipeline(
        worker_conn,
        ScriptedChat.answer("Payment timeout [999] [1]."),
    ).answer(corpus.ws, QUESTION)

    assert "[999]" not in result.answer
    assert "[1]" in result.answer
    assert len(result.citations) == 1


def test_uncited_answer_is_refused(corpus, worker_conn):
    result = pipeline(
        worker_conn,
        ScriptedChat.answer("An unsupported answer."),
    ).answer(corpus.ws, QUESTION)

    assert result.refused
    assert not result.citations


def test_insufficient_context_is_refused(corpus, worker_conn):
    result = pipeline(
        worker_conn,
        ScriptedChat.answer("INSUFFICIENT_", "CONTEXT"),
    ).answer(corpus.ws, QUESTION)

    assert result.refused
    assert not result.citations


def test_empty_workspace_skips_generation(worker_conn, seed):
    tenant = seed.tenant(provider=PROVIDER, model=MODEL)

    llm = ScriptedChat.answer("Must never be generated [1].")

    result = pipeline(worker_conn, llm).answer(
        tenant.ws, QUESTION
    )

    assert result.refused
    assert not result.citations
    assert llm.requests == []
    assert not result.stats.generation_attempted
