"""Strict telemetry and ordered call accounting."""

from uuid import uuid4

import pytest

from evalrag_ai.agent import runs
from evalrag_ai.agent.errors import RunPersistenceError
from evalrag_ai.db.tenant import tenant_tx

pytestmark = pytest.mark.integration


@pytest.fixture
def started(seed, worker_conn):
    tenant = seed.tenant()
    run_id = uuid4()

    runs.start_run(
        worker_conn, tenant.ws, run_id,
        tenant.cfg, {}, "Refund policy?",
    )

    return tenant, run_id


@pytest.mark.parametrize("metadata", [
    {"secret": "credential"},
    {"label": "private_identifier"},
    {"verdict": "arbitrary"},
    {"reason": "document_content"},
    {"queries": True},
    {"queries": -1},
    {"tokens_known": 1},
    {"interrupted": "yes"},
])
def test_metadata_rejects_unapproved_values(metadata):
    with pytest.raises(RunPersistenceError):
        runs.safe_metadata(metadata)


def test_safe_metadata_accepts_only_expected_values():
    value = {
        "verdict": "supported",
        "units": 3,
        "tokens_known": True,
    }

    result = runs.safe_metadata(value)

    assert result == value
    assert result is not value


def test_step_replay_cannot_overwrite_existing_data(
    started, worker_conn
):
    tenant, run_id = started

    args = dict(
        index=0,
        node="verify",
        status="ok",
        duration_ms=3.5,
        output={"verdict": "supported", "units": 2},
    )

    assert runs.record_step(
        worker_conn, tenant.ws, run_id, **args
    ) is True

    assert runs.record_step(
        worker_conn, tenant.ws, run_id, **args
    ) is False

    with pytest.raises(RunPersistenceError):
        runs.record_step(
            worker_conn, tenant.ws, run_id,
            **{**args, "output": {
                "verdict": "unsupported", "units": 2,
            }},
        )

    with tenant_tx(worker_conn, tenant.ws):
        records = worker_conn.execute(
            "SELECT output FROM run_steps WHERE run_id = %s",
            (run_id,),
        ).fetchall()

    assert len(records) == 1
    assert records[0]["output"] == args["output"]


def test_step_rejects_invalid_types(started, worker_conn):
    tenant, run_id = started

    args = dict(
        index=0, node="verify",
        status="ok", duration_ms=1,
    )

    for overrides in (
        {"duration_ms": True},
        {"duration_ms": -0.1},
        {"duration_ms": "5"},
        {"duration_ms": float("nan")},
        {"duration_ms": float("inf")},
        {"node": []},
        {"status": {}},
    ):
        with pytest.raises(RunPersistenceError):
            runs.record_step(
                worker_conn, tenant.ws, run_id,
                **{**args, **overrides},
            )


@pytest.mark.parametrize("purpose", ["generate", "verify"])
def test_mixed_generation_accounting_is_rejected(
    started, worker_conn, purpose
):
    tenant, run_id = started

    with pytest.raises(RunPersistenceError):
        runs.finish_run(
            worker_conn, tenant.ws, run_id,
            status="succeeded",
            answer="Answer",
            refused=False,
            error=None,
            latency_ms=10,
            call=runs.GenerationCall("p", "m", 2, 3, 4),
            calls=[
                runs.LLMCallRecord(purpose, "p", "m", 2, 3, 4),
            ],
        )

    with tenant_tx(worker_conn, tenant.ws):
        run = worker_conn.execute(
            "SELECT status FROM query_runs WHERE id = %s",
            (run_id,),
        ).fetchone()

        count = worker_conn.execute(
            "SELECT count(*) AS n FROM llm_calls WHERE run_id = %s",
            (run_id,),
        ).fetchone()["n"]

    assert run["status"] == "running"
    assert count == 0
