"""Opt-in: the agentic flow through real LangGraph equals the plain driver."""

import json
import threading

import langgraph  # noqa: F401
import pytest

from evalrag_ai.agent import AnswerPipeline
from evalrag_ai.agent.agentic_limits import AgenticLimits
from evalrag_ai.agent.graph import answer_graph, stream_graph
from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.providers.llm import LLMBlocked
from helpers.agent_chat import (
    RoutedChat, grade_first, label, rewrite,
)
from helpers.agent_retriever import RecordingRetriever
from helpers.hybrid_corpus import corpus  # noqa: F401

pytestmark = pytest.mark.integration

Q = "Why did the payment gateway time out?"
ANSWER = "The payment gateway timed out [1]."


def scenarios():
    return {
        "happy": dict(
            classify=[label("in_scope")],
            rewrite=[rewrite("payment gateway timeout")],
            grade=[grade_first(1)], generate=[ANSWER],
        ),
        "chitchat": dict(classify=[label("chitchat")]),
        "unsafe": dict(classify=[label("unsafe")]),
        "blocked": dict(classify=[LLMBlocked("x")]),
        "retry_then_answer": dict(
            classify=[label("in_scope")],
            rewrite=[rewrite("holiday closure"),
                     rewrite("gateway timeout E-4417")],
            grade=[grade_first(0), grade_first(1)],
            generate=[ANSWER],
        ),
        "exhausted": dict(
            classify=[label("in_scope")],
            rewrite=[rewrite("a1"), rewrite("a2"), rewrite("a3")],
            grade=[grade_first(0)] * 3,
        ),
        "bad_json": dict(classify=["nope", "nope"]),
        "rewrite_blocked": dict(
            classify=[label("in_scope")],
            rewrite=[LLMBlocked("blocked")],
        ),
        "rewrite_invalid": dict(
            classify=[label("in_scope")],
            rewrite=["invalid", "invalid"],
        ),
        "grade_blocked": dict(
            classify=[label("in_scope")],
            rewrite=[rewrite("payment gateway timeout")],
            grade=[LLMBlocked("blocked")],
        ),
        "grade_invalid": dict(
            classify=[label("in_scope")],
            rewrite=[rewrite("payment gateway timeout")],
            grade=["invalid", "invalid"],
        ),
        "retry_rewrite_blocked": dict(
            classify=[label("in_scope")],
            rewrite=[
                rewrite("holiday closure"),
                LLMBlocked("blocked"),
            ],
            grade=[grade_first(0)],
        ),
    }


def outcome(events):
    steps = [
        (e.node, e.status) for e in events if e.kind == "step"
    ]
    terminal = [
        e for e in events if e.kind in ("final", "error")
    ]
    assert len(terminal) == 1
    t = terminal[0]

    if t.kind == "error":
        return steps, ("error", t.code)

    r = t.result

    return steps, (
        "final", r.answer, r.refused, r.refusal_reason, r.route,
        r.agent.retrieval_rounds, r.agent.logical_calls,
        len(r.citations),
    )


def build(conn, script):
    llm = RoutedChat(**script)
    return AnswerPipeline(
        conn, RecordingRetriever(conn), llm,
        agentic=AgenticLimits(),
    ), llm


@pytest.mark.parametrize("name", list(scenarios()))
def test_graph_equals_plain(name, corpus, worker_conn):
    plain_pipe, plain_llm = build(worker_conn, scenarios()[name])
    graph_pipe, graph_llm = build(worker_conn, scenarios()[name])

    kw = dict(index_config_id=corpus.cfg, top_k=2)

    plain = list(plain_pipe.stream(corpus.ws, Q, **kw))
    graph = list(stream_graph(graph_pipe, corpus.ws, Q, **kw))

    assert outcome(plain) == outcome(graph)
    assert plain_llm.purposes() == graph_llm.purposes()

    assert plain_pipe.retriever.queries == graph_pipe.retriever.queries

    if name in ("rewrite_blocked", "rewrite_invalid"):
        assert graph_pipe.retriever.queries == []

    if name in (
        "rewrite_blocked",
        "rewrite_invalid",
        "grade_blocked",
        "grade_invalid",
        "retry_rewrite_blocked",
    ):
        assert "generate" not in graph_llm.purposes()



def test_graph_rows_match_plain(corpus, worker_conn):
    sc = scenarios()["happy"]
    p, _ = build(worker_conn, sc)
    g, _ = build(worker_conn, scenarios()["happy"])

    a = p.answer(corpus.ws, Q, index_config_id=corpus.cfg)
    b = answer_graph(g, corpus.ws, Q, index_config_id=corpus.cfg)

    with tenant_tx(worker_conn, corpus.ws):
        def purposes(run_id):
            return sorted(
                list(r.values())[0]
                for r in worker_conn.execute(
                    "SELECT purpose FROM llm_calls WHERE run_id = %s",
                    (run_id,),
                ).fetchall()
            )

        assert purposes(a.run_id) == purposes(b.run_id)


def test_graph_cancel_between_utility_nodes(corpus, worker_conn):
    pipe, llm = build(worker_conn, scenarios()["happy"])

    stream = stream_graph(
        pipe, corpus.ws, Q, index_config_id=corpus.cfg
    )
    next(stream)  # classify start, delivery pending
    stream.close()

    assert llm.purposes() in ([], ["classify"])
    assert "generate" not in llm.purposes()

    with tenant_tx(worker_conn, corpus.ws):
        row = worker_conn.execute(
            "SELECT status, error FROM query_runs"
            " ORDER BY created_at DESC LIMIT 1"
        ).fetchone()

    assert (row["status"], row["error"]) == ("failed", "cancelled")
    assert pipe._active.acquire(blocking=False)


def test_graph_backpressure_holds_next_utility_call(
    corpus, worker_conn
):
    pipe, llm = build(worker_conn, scenarios()["happy"])

    stream = stream_graph(
        pipe, corpus.ws, Q, index_config_id=corpus.cfg
    )

    first = next(stream)
    assert first.node == "classify"

    # The consumer has not asked for more: no model call yet may
    # have been made beyond what the first event required.
    assert llm.purposes() == []

    list(stream)
    assert llm.purposes() == [
        "classify", "rewrite", "grade", "generate",
    ]


def test_graph_runs_with_tracing_disabled(corpus, worker_conn):
    from langsmith.run_helpers import get_tracing_context

    seen = []

    def spy(purpose, request):
        seen.append(get_tracing_context().get("enabled"))

    llm = RoutedChat(on_call=spy, **scenarios()["happy"])
    pipe = AnswerPipeline(
        worker_conn, RecordingRetriever(worker_conn), llm,
        agentic=AgenticLimits(),
    )

    answer_graph(pipe, corpus.ws, Q, index_config_id=corpus.cfg)

    assert seen and all(value is False for value in seen)
