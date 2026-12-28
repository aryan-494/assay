"""Opt-in: verification through real LangGraph equals the plain driver."""

import pytest

pytest.importorskip("langgraph")

from evalrag_ai.agent import AnswerPipeline  # noqa: E402
from evalrag_ai.agent.agentic_limits import AgenticLimits  # noqa: E402
from evalrag_ai.agent.graph import answer_graph, stream_graph  # noqa: E402
from evalrag_ai.agent.verification import VerifyLimits  # noqa: E402
from evalrag_ai.db.tenant import tenant_tx  # noqa: E402
from evalrag_ai.providers.llm import LLMBlocked, LLMUnavailable  # noqa: E402
from helpers.agent_chat import (  # noqa: E402
    RoutedChat, grade_first, label, rewrite, verdicts,
)
from helpers.agent_retriever import RecordingRetriever  # noqa: E402
from helpers.hybrid_corpus import corpus  # noqa: F401,E402

pytestmark = pytest.mark.integration

Q = "Why did the payment gateway time out?"
GOOD = "Error E-4417 means the payment gateway timed out [1]."
BAD = GOOD + " It also charges a fee of 40 dollars [1]."


def base(**extra):
    out = dict(
        classify=[label("in_scope")],
        rewrite=[rewrite("payment gateway timeout cause")],
        grade=[grade_first(1)],
        generate=[GOOD],
        verify=[verdicts("supported")],
    )
    out.update(extra)
    return out


def scenarios():
    return {
        "grounded": base(),
        "regenerated": base(
            generate=[BAD, GOOD],
            verify=[verdicts("supported", "unsupported"),
                    verdicts("supported")],
        ),
        "exhausted": base(
            generate=[BAD, BAD],
            verify=[verdicts("supported", "unsupported")] * 2,
        ),
        "contradicted": base(
            generate=[GOOD, GOOD],
            verify=[verdicts("contradicted")] * 2,
        ),
        "fabricated_citation": base(
            generate=["Error E-4417 timed out the gateway [9].", GOOD],
        ),
        "fabricated_number": base(
            generate=["Retry the charge after 99 minutes [1]."] * 2,
            verify=[verdicts("supported")] * 2,
        ),
        "sentinel": base(generate=["INSUFFICIENT_CONTEXT"], verify=[]),
        "malformed_then_repaired": base(
            verify=["garbage", verdicts("supported")]
        ),
        "malformed_twice": base(verify=["garbage", "garbage"]),
        "verify_blocked": base(verify=[LLMBlocked("x")]),
        "verify_unavailable": base(verify=[LLMUnavailable("x")]),
        "regenerate_unavailable": base(
            generate=[BAD, LLMUnavailable("x")],
            verify=[verdicts("supported", "unsupported")],
        ),
    }


def build(conn, script, *, regen=1, **kw):
    llm = RoutedChat(**script)
    return AnswerPipeline(
        conn, RecordingRetriever(conn), llm,
        agentic=AgenticLimits(),
        verify=VerifyLimits(max_regenerations=regen), **kw,
    ), llm


def outcome(events):
    steps = [(e.node, e.status) for e in events if e.kind == "step"]
    terminal = [e for e in events if e.kind in ("final", "error")]
    assert len(terminal) == 1
    t = terminal[0]

    if t.kind == "error":
        return steps, ("error", t.code)

    r = t.result
    return steps, (
        "final", r.answer, r.refused, r.refusal_reason, r.grounded,
        r.regenerations, r.agent.logical_calls, r.agent.generations,
        r.agent.verifications, len(r.citations),
    )


def persisted(conn, corpus, events):
    t = [e for e in events if e.kind in ("final", "error")][0]
    run_id = t.run_id

    with tenant_tx(conn, corpus.ws):
        run = conn.execute(
            "SELECT status, refused, error, grounded, regenerations,"
            " input_tokens, output_tokens FROM query_runs WHERE id = %s",
            (run_id,),
        ).fetchone()
        calls = [r["purpose"] for r in conn.execute(
            "SELECT purpose FROM llm_calls WHERE run_id = %s ORDER BY id",
            (run_id,),
        ).fetchall()]
        steps = [(r["node"], r["status"]) for r in conn.execute(
            "SELECT node, status FROM run_steps WHERE run_id = %s"
            " ORDER BY step_index", (run_id,),
        ).fetchall()]

    return dict(run), calls, steps


@pytest.mark.parametrize("name", list(scenarios()))
def test_graph_equals_plain_for_verification(name, corpus, worker_conn):
    plain_pipe, plain_llm = build(worker_conn, scenarios()[name])
    graph_pipe, graph_llm = build(worker_conn, scenarios()[name])

    kw = dict(index_config_id=corpus.cfg, top_k=2)

    plain = list(plain_pipe.stream(corpus.ws, Q, **kw))
    graph = list(stream_graph(graph_pipe, corpus.ws, Q, **kw))

    assert outcome(plain) == outcome(graph)
    assert plain_llm.purposes() == graph_llm.purposes()
    assert persisted(worker_conn, corpus, plain) == persisted(
        worker_conn, corpus, graph
    )

    # No draft text is ever delivered before the final result.
    assert not [e for e in graph if e.kind == "token"]


def test_graph_respects_regeneration_cap(corpus, worker_conn):
    sc = scenarios()["exhausted"]
    sc["generate"] = [BAD] * 4
    sc["verify"] = [verdicts("supported", "unsupported")] * 4
    pipe, llm = build(worker_conn, sc, regen=2)

    list(stream_graph(pipe, corpus.ws, Q, index_config_id=corpus.cfg))

    assert llm.purposes().count("generate") == 3
    assert llm.purposes().count("verify") == 3


def test_graph_cancel_during_verify_leaves_telemetry(corpus, worker_conn):
    pipe, llm = build(worker_conn, scenarios()["grounded"])
    stream = stream_graph(
        pipe, corpus.ws, Q, index_config_id=corpus.cfg
    )

    for event in stream:
        if event.kind == "step" and event.node == "verify":
            stream.close()
            break

    assert "verify" not in llm.purposes()

    with tenant_tx(worker_conn, corpus.ws):
        run = worker_conn.execute(
            "SELECT id, status, error FROM query_runs"
            " ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        steps = worker_conn.execute(
            "SELECT node, status FROM run_steps WHERE run_id = %s"
            " ORDER BY step_index", (run["id"],),
        ).fetchall()

    assert (run["status"], run["error"]) == ("failed", "cancelled")
    assert steps[-1]["node"] == "verify" and steps[-1]["status"] == "error"
    assert pipe._active.acquire(blocking=False)


def test_graph_backpressure_holds_verification(corpus, worker_conn):
    pipe, llm = build(worker_conn, scenarios()["grounded"])
    stream = stream_graph(
        pipe, corpus.ws, Q, index_config_id=corpus.cfg
    )

    assert next(stream).node == "classify"
    assert llm.purposes() == []

    list(stream)
    assert llm.purposes() == [
        "classify", "rewrite", "grade", "generate", "verify",
    ]


def test_graph_verification_runs_with_tracing_disabled(
    corpus, worker_conn
):
    from langsmith.run_helpers import get_tracing_context

    seen = []

    def spy(purpose, request):
        seen.append((purpose, get_tracing_context().get("enabled")))

    llm = RoutedChat(on_call=spy, **scenarios()["regenerated"])
    pipe = AnswerPipeline(
        worker_conn, RecordingRetriever(worker_conn), llm,
        agentic=AgenticLimits(), verify=VerifyLimits(),
    )

    answer_graph(pipe, corpus.ws, Q, index_config_id=corpus.cfg)

    assert {p for p, _ in seen} >= {"generate", "verify"}
    assert all(enabled is False for _, enabled in seen)


def test_graph_verification_off_still_streams_tokens(corpus, worker_conn):
    llm = RoutedChat(**base(verify=[]))
    pipe = AnswerPipeline(
        worker_conn, RecordingRetriever(worker_conn), llm,
        agentic=AgenticLimits(),
    )

    events = list(stream_graph(
        pipe, corpus.ws, Q, index_config_id=corpus.cfg
    ))

    assert [e for e in events if e.kind == "token"]
    assert "verify" not in llm.purposes()


@pytest.mark.parametrize("status,nth", [
    ("end", 1),
    ("start", 2),
])
def test_graph_cancel_generation_accounting(
    corpus, worker_conn, status, nth
):
    scenario = "grounded" if nth == 1 else "regenerated"
    pipe, llm = build(worker_conn, scenarios()[scenario])

    events = stream_graph(
        pipe, corpus.ws, Q, index_config_id=corpus.cfg
    )

    seen = 0
    run_id = None

    try:
        for event in events:
            if event.kind == "step" and event.node == "generate":
                if event.status == status:
                    seen += 1

                    if seen == nth:
                        run_id = event.run_id
                        break
    finally:
        events.close()

    assert run_id is not None

    with tenant_tx(worker_conn, corpus.ws):
        run = worker_conn.execute(
            "SELECT status, error, answer, regenerations, "
            "input_tokens, output_tokens "
            "FROM query_runs WHERE id = %s",
            (run_id,),
        ).fetchone()

        calls = worker_conn.execute(
            "SELECT purpose, input_tokens, output_tokens "
            "FROM llm_calls WHERE run_id = %s ORDER BY id",
            (run_id,),
        ).fetchall()

    assert run["status"] == "failed"
    assert run["error"] == "cancelled"
    assert run["answer"] is None
    assert run["regenerations"] == 0

    assert [c["purpose"] for c in calls] == llm.purposes()
    assert llm.purposes().count("generate") == 1
    assert run["input_tokens"] == sum(c["input_tokens"] for c in calls)
    assert run["output_tokens"] == sum(c["output_tokens"] for c in calls)

    assert pipe._active.acquire(blocking=False)
    pipe._active.release()
