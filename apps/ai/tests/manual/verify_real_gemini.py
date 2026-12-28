"""Opt-in real Gemini acceptance for semantic verification.

Run:  ASSAY_REAL_GEMINI_CHECK=1 pytest tests/manual/verify_real_gemini.py -s
Needs GEMINI_API_KEY and LLM_MODEL (optionally JUDGE_MODEL).
Assertions cover structural integrity and the known refund fixture. Live
model wording may vary.
"""

import json
import os
from uuid import UUID, uuid4

import pytest

from evalrag_ai.agent import cli
from evalrag_ai.db.tenant import tenant_tx
from helpers.hybrid_corpus import corpus  # noqa: F401

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("ASSAY_REAL_GEMINI_CHECK") != "1",
        reason="Explicit opt-in required for live API calls",
    ),
]


def ask(corpus, settings, monkeypatch, capsys, question, graph):
    monkeypatch.setattr(cli, "load_settings", lambda: settings)

    args = [
        "ask", "--request-id", str(uuid4()),
        "--workspace", str(corpus.ws), "--config", str(corpus.cfg),
        "--mode", "fts", "-k", "3", "--agentic", "--verify", "--json",
    ]

    if graph:
        args.append("--graph")

    code = cli.main([*args, question])
    out = capsys.readouterr()
    assert code == 0, out.err
    return json.loads(out.out)


def rows(conn, corpus, run_id):
    with tenant_tx(conn, corpus.ws):
        run = conn.execute(
            "SELECT status, grounded, regenerations, refused,"
            " input_tokens, output_tokens FROM query_runs WHERE id = %s",
            (UUID(run_id),),
        ).fetchone()
        calls = conn.execute(
            "SELECT purpose, input_tokens, output_tokens, price_known"
            " FROM llm_calls WHERE run_id = %s ORDER BY id",
            (UUID(run_id),),
        ).fetchall()
        steps = conn.execute(
            "SELECT node, status, output FROM run_steps"
            " WHERE run_id = %s ORDER BY step_index", (UUID(run_id),),
        ).fetchall()

    return run, calls, steps


@pytest.mark.parametrize("graph", [False, True])
def test_answerable_question_is_verified(
    corpus, settings, worker_conn, monkeypatch, capsys, graph
):
    r = ask(corpus, settings, monkeypatch, capsys,
            "What is the refund policy?", graph)
    run, calls, steps = rows(worker_conn, corpus, r["run_id"])
    purposes = [c["purpose"] for c in calls]

    assert run["status"] == "succeeded"
    assert purposes.count("generate") == 1 + r["regenerations"]
    assert 1 <= purposes.count("verify") <= 2 * purposes.count("generate")
    assert r["agent"]["logical_calls"] <= 12
    assert len(calls) == r["agent"]["logical_calls"]
    assert run["input_tokens"] == sum(c["input_tokens"] for c in calls)
    assert [s["node"] for s in steps][-1] == "finalize"

    assert not r["refused"], r["refusal_reason"]
    assert r["grounded"] is True
    assert run["grounded"] is True
    assert not run["refused"]
    assert r["citations"]
    assert any(c["filename"] == "refunds.txt" for c in r["citations"])
    assert "30" in r["answer"] or "thirty" in r["answer"].lower()
    assert run["output_tokens"] == sum(c["output_tokens"] for c in calls)
    assert all(c["price_known"] is False for c in calls)
    assert r["stats"]["run_recorded"]

    print("\nREAL GEMINI VERIFY", "graph" if graph else "plain")
    print("purposes:", purposes)
    print("grounded:", r["grounded"], "regenerations:", r["regenerations"])
    print("refused:", r["refused"], r["refusal_reason"])
    print("answer:", r["answer"])


def test_unanswerable_question_is_never_published_as_grounded(
    corpus, settings, worker_conn, monkeypatch, capsys
):
    r = ask(corpus, settings, monkeypatch, capsys,
            "What is the boiling point of tungsten?", False)

    assert r["refused"], r["answer"]
    assert r["grounded"] is not True
    assert r["citations"] == []
