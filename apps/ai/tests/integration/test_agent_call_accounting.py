"""Run totals and individual provider usage must reconcile."""

from collections import Counter
from uuid import uuid4

import pytest

from evalrag_ai.agent import runs
from evalrag_ai.db.tenant import tenant_tx


@pytest.mark.integration
def test_run_totals_reconcile_with_generation_and_repair_rows(seed, worker_conn):
    tenant = seed.tenant()
    run_id = uuid4()
    runs.start_run(worker_conn, tenant.ws, run_id, tenant.cfg, {}, "Refund policy?")

    runs.finish_run(
        worker_conn, tenant.ws, run_id,
        status="succeeded", answer="Refund policy [1].", refused=False,
        error=None, latency_ms=25,
        call=runs.GenerationCall("scripted", "generator", 8, 4, 5),
        calls=[
            runs.LLMCallRecord("classify", "scripted", "utility", 2, 2, 3),
            runs.LLMCallRecord("grade", "scripted", "utility", 5, 7, None),
            runs.LLMCallRecord("grade", "scripted", "utility", 3, 1, 2, repair=True),
        ],
    )

    with tenant_tx(worker_conn, tenant.ws):
        run = worker_conn.execute(
            "SELECT input_tokens, output_tokens, pipeline_config "
            "FROM query_runs WHERE id = %s", (run_id,),
        ).fetchone()
        rows = worker_conn.execute(
            "SELECT purpose, input_tokens, output_tokens "
            "FROM llm_calls WHERE run_id = %s", (run_id,),
        ).fetchall()

    assert (run["input_tokens"], run["output_tokens"]) == (14, 10)
    assert Counter(
        (r["purpose"], r["input_tokens"], r["output_tokens"]) for r in rows
    ) == Counter([
        ("generate", 4, 5),
        ("classify", 2, 3),
        ("grade", 7, 0),
        ("grade", 1, 2),
    ])
    flags = run["pipeline_config"]["utility_calls"]
    assert [(f["repair"], f["output_known"]) for f in flags] == [
        (False, True), (False, False), (True, True),
    ]
