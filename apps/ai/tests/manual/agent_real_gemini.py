"""Opt-in real Gemini, PostgreSQL and optional LangGraph checks."""

import json
import os
from uuid import UUID

import pytest

from evalrag_ai.agent import cli
from evalrag_ai.agent.config import load_generation_settings
from evalrag_ai.db.tenant import tenant_tx
from helpers.hybrid_corpus import corpus

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("ASSAY_REAL_GEMINI_CHECK") != "1",
        reason="Explicit opt-in required for live API calls",
    ),
]


@pytest.mark.parametrize("use_graph", [False, True])
def test_real_gemini_cited_answer(
    corpus, settings, worker_conn,
    monkeypatch, capsys, use_graph
):
    generation = load_generation_settings()

    monkeypatch.setattr(
        cli, "load_settings", lambda: settings
    )

    args = [
        "ask",
        "--workspace", str(corpus.ws),
        "--config", str(corpus.cfg),
        "--mode", "fts",
        "-k", "3",
        "--json",
        "What is the refund policy?",
    ]

    if use_graph:
        args.append("--graph")

    exit_code = cli.main(args)

    captured = capsys.readouterr()

    assert exit_code == 0, captured.err

    result = json.loads(captured.out)

    assert not result["refused"]
    assert result["citations"]
    assert result["stats"]["run_recorded"]

    assert any(
        citation["filename"] == "refunds.txt"
        for citation in result["citations"]
    )

    run_id = UUID(result["run_id"])

    with tenant_tx(worker_conn, corpus.ws):
        run = worker_conn.execute(
            "SELECT * FROM query_runs WHERE id = %s",
            (run_id,),
        ).fetchone()

        calls = worker_conn.execute(
            "SELECT * FROM llm_calls WHERE run_id = %s",
            (run_id,),
        ).fetchall()

        for citation in result["citations"]:
            chunk = worker_conn.execute(
                "SELECT * FROM chunks WHERE id = %s",
                (UUID(citation["chunk_id"]),),
            ).fetchone()

            assert chunk is not None
            assert chunk["workspace_id"] == corpus.ws
            assert chunk["index_config_id"] == corpus.cfg

    assert run["status"] == "succeeded"
    assert run["answer"] == result["answer"]
    assert run["grounded"] is None

    assert len(calls) == 1
    assert calls[0]["provider"] == "gemini"
    assert calls[0]["model"] == generation.llm_model
    assert calls[0]["input_tokens"] > 0
    assert calls[0]["output_tokens"] > 0
    assert not calls[0]["price_known"]

    print("\nREAL GEMINI ACCEPTANCE")
    print("Execution:", "LangGraph" if use_graph else "Python")
    print("Model:", generation.llm_model)
    print("Answer:", result["answer"])
    print("Citations:", [
        citation["filename"]
        for citation in result["citations"]
    ])
    print("Stats:", result["stats"])
