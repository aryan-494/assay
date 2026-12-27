"""Generation run lifecycle, idempotency and atomic persistence."""

from uuid import uuid4

import psycopg
import pytest
from psycopg import pq

from evalrag_ai.agent.errors import (
    RunAlreadyExists,
    RunPersistenceError,
)
from evalrag_ai.agent.runs import (
    GenerationCall,
    finish_run,
    resolve_index_config,
    run_id_for,
    start_run,
)
from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.retrieval.errors import IndexConfigNotFound


pytestmark = pytest.mark.integration


@pytest.fixture
def tenant(seed):
    return seed.tenant()


def row(conn, workspace, run_id):
    with tenant_tx(conn, workspace):
        return conn.execute(
            """
            SELECT *
            FROM query_runs
            WHERE id = %s
            """,
            (run_id,),
        ).fetchone()


def calls(conn, workspace, run_id):
    with tenant_tx(conn, workspace):
        return conn.execute(
            """
            SELECT *
            FROM llm_calls
            WHERE run_id = %s
            """,
            (run_id,),
        ).fetchall()


def start(conn, tenant, request_id=None):
    run_id = run_id_for(tenant.ws, request_id)

    start_run(
        conn,
        tenant.ws,
        run_id,
        tenant.cfg,
        {"prompt_version": "v1"},
        "How do refunds work?",
    )

    return run_id


def test_default_recipe_resolution(worker_conn, tenant):
    assert resolve_index_config(
        worker_conn, tenant.ws, None
    ) == tenant.cfg


def test_cross_workspace_recipe_rejected(
    worker_conn, tenant, seed
):
    other = seed.tenant()

    with pytest.raises(IndexConfigNotFound):
        resolve_index_config(
            worker_conn,
            tenant.ws,
            other.cfg,
        )

    with pytest.raises(IndexConfigNotFound):
        start_run(
            worker_conn,
            tenant.ws,
            uuid4(),
            other.cfg,
            {},
            "question",
        )


def test_run_start_is_committed(worker_conn, tenant):
    run_id = start(worker_conn, tenant)

    result = row(worker_conn, tenant.ws, run_id)

    assert result["status"] == "running"
    assert result["pipeline_config"]["prompt_version"] == "v1"
    assert result["finished_at"] is None

    assert worker_conn.info.transaction_status == (
        pq.TransactionStatus.IDLE
    )


def test_duplicate_request_cannot_start_twice(
    worker_conn, tenant
):
    request_id = uuid4()

    first = start(worker_conn, tenant, request_id)

    with pytest.raises(RunAlreadyExists):
        start(worker_conn, tenant, request_id)

    assert run_id_for(tenant.ws, request_id) == first


def test_same_request_id_is_independent_across_workspaces(
    worker_conn, tenant, seed
):
    other = seed.tenant()
    request_id = uuid4()

    first = start(worker_conn, tenant, request_id)
    second = start(worker_conn, other, request_id)

    assert first != second

    assert row(worker_conn, tenant.ws, first) is not None
    assert row(worker_conn, tenant.ws, second) is None

    assert row(worker_conn, other.ws, second) is not None
    assert row(worker_conn, other.ws, first) is None


def test_success_records_run_and_call_atomically(
    worker_conn, tenant
):
    run_id = start(worker_conn, tenant)

    finish_run(
        worker_conn,
        tenant.ws,
        run_id,
        status="succeeded",
        answer="Refund within 30 days [1].",
        refused=False,
        error=None,
        latency_ms=125,
        call=GenerationCall(
            "scripted", "test-model",
            latency_ms=100,
            input_tokens=50,
            output_tokens=10,
        ),
    )

    result = row(worker_conn, tenant.ws, run_id)
    records = calls(worker_conn, tenant.ws, run_id)

    assert result["status"] == "succeeded"
    assert result["finished_at"] is not None
    assert result["input_tokens"] == 50
    assert result["output_tokens"] == 10
    assert result["grounded"] is None

    assert len(records) == 1
    assert records[0]["purpose"] == "generate"
    assert records[0]["price_known"] is False
    assert float(records[0]["cost_usd"]) == 0

    assert result["pipeline_config"]["generation_usage"] == {
        "input_known": True,
        "output_known": True,
        "price_known": False,
    }


def test_failed_generation_with_unknown_usage_is_recorded(
    worker_conn, tenant
):
    run_id = start(worker_conn, tenant)

    finish_run(
        worker_conn,
        tenant.ws,
        run_id,
        status="failed",
        answer=None,
        refused=False,
        error="llm_timeout",
        latency_ms=100,
        call=GenerationCall(
            "scripted", "test-model", 90,
        ),
    )

    result = row(worker_conn, tenant.ws, run_id)
    records = calls(worker_conn, tenant.ws, run_id)

    assert result["status"] == "failed"
    assert result["error"] == "llm_timeout"
    assert result["answer"] is None
    assert len(records) == 1

    assert result["pipeline_config"]["generation_usage"] == {
        "input_known": False,
        "output_known": False,
        "price_known": False,
    }


def test_refusal_without_generation_has_no_llm_call(
    worker_conn, tenant
):
    run_id = start(worker_conn, tenant)

    finish_run(
        worker_conn,
        tenant.ws,
        run_id,
        status="succeeded",
        answer="No evidence available.",
        refused=True,
        error=None,
        latency_ms=10,
    )

    result = row(worker_conn, tenant.ws, run_id)

    assert result["refused"]
    assert not result["pipeline_config"]["generation_attempted"]
    assert calls(worker_conn, tenant.ws, run_id) == []


def test_finalizing_twice_cannot_duplicate_call(
    worker_conn, tenant
):
    run_id = start(worker_conn, tenant)

    kwargs = {
        "status": "succeeded",
        "answer": "Answer [1].",
        "refused": False,
        "error": None,
        "latency_ms": 20,
        "call": GenerationCall("scripted", "m", 10),
    }

    finish_run(
        worker_conn, tenant.ws, run_id, **kwargs
    )

    with pytest.raises(RunPersistenceError):
        finish_run(
            worker_conn, tenant.ws, run_id, **kwargs
        )

    assert len(calls(worker_conn, tenant.ws, run_id)) == 1


def test_other_tenant_cannot_finalize_run(
    worker_conn, tenant, seed
):
    other = seed.tenant()

    run_id = start(worker_conn, tenant)

    with pytest.raises(RunPersistenceError):
        finish_run(
            worker_conn,
            other.ws,
            run_id,
            status="failed",
            answer=None,
            refused=False,
            error="cancelled",
            latency_ms=1,
        )

    assert row(worker_conn, tenant.ws, run_id)["status"] == (
        "running"
    )


def test_call_insert_failure_rolls_back_run_update(
    worker_conn, tenant
):
    run_id = start(worker_conn, tenant)

    class FaultingConnection:
        def __getattr__(self, name):
            return getattr(worker_conn, name)

        def execute(self, sql, *args, **kwargs):
            if "INSERT INTO llm_calls" in str(sql):
                raise psycopg.errors.CheckViolation(
                    "private database failure"
                )

            return worker_conn.execute(
                sql, *args, **kwargs
            )

    kwargs = {
        "status": "succeeded",
        "answer": "Answer [1].",
        "refused": False,
        "error": None,
        "latency_ms": 20,
        "call": GenerationCall("scripted", "m", 10),
    }

    with pytest.raises(RunPersistenceError) as exc:
        finish_run(
            FaultingConnection(),
            tenant.ws,
            run_id,
            **kwargs,
        )

    assert "private database failure" not in str(exc.value)

    assert row(worker_conn, tenant.ws, run_id)["status"] == (
        "running"
    )

    assert calls(worker_conn, tenant.ws, run_id) == []

    # Retrying the atomic finalization is safe.
    finish_run(
        worker_conn, tenant.ws, run_id, **kwargs
    )

    assert len(calls(worker_conn, tenant.ws, run_id)) == 1
