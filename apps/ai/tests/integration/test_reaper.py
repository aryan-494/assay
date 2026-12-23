import threading

import pytest

from evalrag_ai.db.tenant import connect
from evalrag_ai.worker.queue import claim_job
from evalrag_ai.worker.reaper import reap_stale_jobs
from helpers.env import get_env

pytestmark = pytest.mark.integration
KW = dict(stale_after=60.0, base=5.0, cap=900.0)


def running_job(seed, worker_conn, t, name, *, silent_for=None):
    doc, jid = seed.document(t, name.encode())
    job = claim_job(worker_conn, "w-crashed", workspace_ids=[t.ws])
    assert job.id == jid
    if silent_for is not None:
        seed.owner.execute("UPDATE jobs SET heartbeat_at = now() - make_interval(secs => %s) WHERE id = %s", (silent_for, jid))
    return doc, jid


def test_stale_job_is_requeued_with_backoff(seed, worker_conn, owner, q):
    t = seed.tenant()
    doc, jid = running_job(seed, worker_conn, t, "stale one", silent_for=300)
    res = reap_stale_jobs(worker_conn, workspace_ids=[t.ws], **KW)
    assert [(r.job_id, r.status, r.previous_owner) for r in res] == [(jid, "queued", "w-crashed")]
    r = owner.execute("SELECT status, attempts, locked_by, last_error, EXTRACT(EPOCH FROM (run_after - now()))::float8 AS d FROM jobs WHERE id = %s", (jid,)).fetchone()
    assert r["status"] == "queued" and r["locked_by"] is None and r["attempts"] == 1 and "stopped responding" in r["last_error"] and 2 < r["d"] < 8
    idx = q(t, "SELECT status, error FROM document_index_status WHERE document_id = %s", (doc,))[0]
    assert idx["status"] == "queued" and "Retrying" in idx["error"]


def test_healthy_and_unrelated_jobs_are_left_alone(seed, worker_conn, owner):
    t, other = seed.tenant(), seed.tenant()
    _, fresh = running_job(seed, worker_conn, t, "fresh", silent_for=5)
    _, theirs = running_job(seed, worker_conn, other, "other tenant stale", silent_for=300)
    assert reap_stale_jobs(worker_conn, workspace_ids=[t.ws], **KW) == []  # fresh heartbeat; the stale one is out of scope
    assert {r["status"] for r in owner.execute("SELECT status FROM jobs WHERE id = ANY(%s)", ([fresh, theirs],)).fetchall()} == {"running"}


def test_job_with_no_attempts_left_becomes_dead_and_document_failed(seed, worker_conn, owner, q):
    t = seed.tenant()
    doc, jid = running_job(seed, worker_conn, t, "poison", silent_for=300)
    owner.execute("UPDATE jobs SET max_attempts = 1 WHERE id = %s", (jid,))
    res = reap_stale_jobs(worker_conn, workspace_ids=[t.ws], **KW)
    assert res[0].status == "dead"
    assert owner.execute("SELECT status, finished_at FROM jobs WHERE id = %s", (jid,)).fetchone()["status"] == "dead"
    assert q(t, "SELECT status, error FROM documents WHERE id = %s", (doc,))[0]["status"] == "failed"


def test_poison_pill_cannot_loop_forever(seed, worker_conn, owner):
    """A job that kills every worker: each claim costs an attempt, so the reaper ends it after max_attempts."""
    t = seed.tenant()
    doc, jid = seed.document(t, b"kills the worker")
    owner.execute("UPDATE jobs SET max_attempts = 3 WHERE id = %s", (jid,))
    claims = 0
    for _ in range(10):
        owner.execute("UPDATE jobs SET run_after = now() WHERE id = %s AND status = 'queued'", (jid,))
        job = claim_job(worker_conn, "w-doomed", workspace_ids=[t.ws])
        if job is None:
            break
        claims += 1
        owner.execute("UPDATE jobs SET heartbeat_at = now() - interval '5 minutes' WHERE id = %s", (jid,))  # the worker "died"
        reap_stale_jobs(worker_conn, workspace_ids=[t.ws], **KW)
    assert claims == 3
    assert owner.execute("SELECT status, attempts FROM jobs WHERE id = %s", (jid,)).fetchone() == {"status": "dead", "attempts": 3}


def test_concurrent_reapers_never_handle_a_job_twice(seed, worker_conn, owner):
    t = seed.tenant()
    ids = {running_job(seed, worker_conn, t, f"stale {i}", silent_for=300)[1] for i in range(12)}
    results, lock = [], threading.Lock()

    def go():
        conn = connect(get_env("DATABASE_URL_WORKER"))
        got = reap_stale_jobs(conn, workspace_ids=[t.ws], **KW)
        with lock:
            results.extend(r.job_id for r in got)
        conn.close()

    ths = [threading.Thread(target=go) for _ in range(4)]
    [x.start() for x in ths]
    [x.join() for x in ths]
    assert sorted(results) == sorted(ids)  # each exactly once
    assert {r["attempts"] for r in owner.execute("SELECT attempts FROM jobs WHERE id = ANY(%s)", (list(ids),)).fetchall()} == {1}


def test_reaped_job_is_processed_normally_afterwards(seed, worker_conn, deps, owner, q):
    from evalrag_ai.worker.handlers.ingest_document import run_ingest_job

    t = seed.tenant()
    body = ("A sentence about recovery after a crash. " * 40).encode()
    doc, jid = running_job(seed, worker_conn, t, body.decode(), silent_for=300)
    reap_stale_jobs(worker_conn, workspace_ids=[t.ws], **KW)
    owner.execute("UPDATE jobs SET run_after = now() WHERE id = %s", (jid,))
    job = claim_job(worker_conn, "w-recovery", workspace_ids=[t.ws])
    assert job.attempts == 2
    assert run_ingest_job(worker_conn, job, "w-recovery", deps) == "succeeded"
    assert q(t, "SELECT status FROM documents WHERE id = %s", (doc,))[0]["status"] == "ready"
    n = q(t, "SELECT count(*) n FROM chunks WHERE document_id = %s", (doc,))[0]["n"]
    assert n > 1 and q(t, "SELECT count(*) n FROM chunk_embeddings WHERE workspace_id = %s", (t.ws,))[0]["n"] == n


def test_reaper_skips_a_job_another_transaction_is_handling(seed, worker_conn, owner, conn2):
    """SKIP LOCKED: a row locked elsewhere is ignored at once instead of making the reaper wait (or double-handle it)."""
    t = seed.tenant()
    _, jid = running_job(seed, worker_conn, t, "locked elsewhere", silent_for=300)
    worker_conn.execute("SET lock_timeout = '1s'")
    with conn2.transaction():
        conn2.execute("SELECT 1 FROM jobs WHERE id = %s FOR UPDATE", (jid,))
        assert reap_stale_jobs(worker_conn, workspace_ids=[t.ws], **KW) == []
    assert owner.execute("SELECT status FROM jobs WHERE id = %s", (jid,)).fetchone()["status"] == "running"
    worker_conn.execute("RESET lock_timeout")
    assert len(reap_stale_jobs(worker_conn, workspace_ids=[t.ws], **KW)) == 1
