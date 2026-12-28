"""Opt-in real Gemini acceptance for the agentic flow.

Run:  ASSAY_REAL_GEMINI_CHECK=1 pytest tests/manual/agentic_real_gemini.py -s
Needs GEMINI_API_KEY and LLM_MODEL (and the usual database URLs).
Assertions are structural: live models are not deterministic, so wording
and exact relevance verdicts are printed, not asserted.
"""

import json
import os
from uuid import UUID, uuid4

import pytest

from evalrag_ai.agent import cli
from evalrag_ai.agent.runs import run_id_for
from evalrag_ai.agent.config import load_generation_settings
from evalrag_ai.db.tenant import tenant_tx
from helpers.hybrid_corpus import corpus  # noqa: F401

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("ASSAY_REAL_GEMINI_CHECK") != "1",
        reason="Explicit opt-in required for live API calls",
    ),
]


def ask(corpus, settings, worker_conn, monkeypatch, capsys, question, graph):
    monkeypatch.setattr(cli, "load_settings", lambda: settings)

    request_id = uuid4()

    args = [
        "ask", "--request-id", str(request_id), "--workspace", str(corpus.ws),
        "--config", str(corpus.cfg),
        "--mode", "fts", "-k", "3", "--agentic", "--json",
    ]

    if graph:
        args.append("--graph")

    code = cli.main([*args, question])
    out = capsys.readouterr()

    if code != 0:
        run_id = run_id_for(corpus.ws, request_id)

        with tenant_tx(worker_conn, corpus.ws):
            run = worker_conn.execute(
                "SELECT status, error, latency_ms, retrieval_retries "
                "FROM query_runs WHERE id = %s",
                (run_id,),
            ).fetchone()

            calls = worker_conn.execute(
                "SELECT purpose, latency_ms, input_tokens, output_tokens "
                "FROM llm_calls WHERE run_id = %s ORDER BY id",
                (run_id,),
            ).fetchall()

        print("FAILED RUN:", run)
        print("LLM CALL DIAGNOSTICS:", calls)

    assert code == 0, out.err
    return json.loads(out.out)


def db_calls(conn, corpus, result):
    with tenant_tx(conn, corpus.ws):
        return conn.execute(
            "SELECT purpose, input_tokens, output_tokens, price_known"
            " FROM llm_calls WHERE run_id = %s ORDER BY id",
            (UUID(result["run_id"]),),
        ).fetchall()


@pytest.mark.parametrize("graph", [False, True])
def test_in_scope_question(
    corpus, settings, worker_conn, monkeypatch, capsys, graph
):
    r = ask(
        corpus, settings, worker_conn, monkeypatch, capsys,
        "What is the refund policy?", graph,
    )

    assert r["route"] == "in_scope"
    assert r["agent"]["logical_calls"] <= 12
    assert r["stats"]["run_recorded"]

    purposes = [c["purpose"] for c in db_calls(worker_conn, corpus, r)]

    for needed in ("classify", "rewrite", "grade"):
        assert needed in purposes

    assert all(
        c["price_known"] is False
        for c in db_calls(worker_conn, corpus, r)
    )

    assert not r["refused"], r["refusal_reason"]
    assert "generate" in purposes
    assert r["citations"]
    assert "30" in r["answer"] or "thirty" in r["answer"].lower()

    assert any(
        c["filename"] == "refunds.txt"
        for c in r["citations"]
    )

    records = db_calls(worker_conn, corpus, r)

    with tenant_tx(worker_conn, corpus.ws):
        run = worker_conn.execute(
            "SELECT status, input_tokens, output_tokens, retrieval_retries "
            "FROM query_runs WHERE id = %s",
            (UUID(r["run_id"]),),
        ).fetchone()

    assert run["status"] == "succeeded"
    assert run["input_tokens"] == sum(c["input_tokens"] for c in records)
    assert run["output_tokens"] == sum(c["output_tokens"] for c in records)

    assert run["retrieval_retries"] == max(
        0, r["agent"]["retrieval_rounds"] - 1
    )

    assert len(records) == r["agent"]["logical_calls"]

    print("\nREAL GEMINI AGENTIC", "graph" if graph else "plain")
    print("model:", load_generation_settings().llm_model)
    print("purposes:", purposes)
    print("agent:", r["agent"])
    print("refused:", r["refused"], r["refusal_reason"])
    print("answer:", r["answer"])


def test_chitchat_skips_retrieval(
    corpus, settings, worker_conn, monkeypatch, capsys
):
    r = ask(
        corpus, settings, worker_conn, monkeypatch, capsys,
        "Hi! Thanks for the help.", False,
    )

    purposes = [c["purpose"] for c in db_calls(worker_conn, corpus, r)]

    assert r["route"] == "chitchat"
    assert purposes == ["classify"]
    assert r["citations"] == []


def test_unanswerable_question_never_fabricates_citations(
    corpus, settings, worker_conn, monkeypatch, capsys
):
    r = ask(
        corpus, settings, worker_conn, monkeypatch, capsys,
        "What is the boiling point of tungsten?", False,
    )

    assert r["agent"]["retrieval_rounds"] <= 3
    assert r["agent"]["logical_calls"] <= 12

    assert r["refused"], r["answer"]
    assert r["citations"] == []
