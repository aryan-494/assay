import pytest

from evalrag_ai.worker.lifecycle import fail_job, release_job
from evalrag_ai.worker.queue import claim_job

pytestmark = pytest.mark.integration


def claimed(seed, worker_conn, *, attempts=None, max_attempts=None, owner=None):
    t = seed.tenant()
    doc, jid = seed.document(t, b"lifecycle test document")
    if attempts is not None or max_attempts is not None:
        seed.owner.execute("UPDATE jobs SET attempts = COALESCE(%s, attempts), max_attempts = COALESCE(%s, max_attempts) WHERE id = %s", (None if attempts is None else attempts - 1, max_attempts, jid))
    job = claim_job(worker_conn, "w-1", workspace_ids=[t.ws])
    assert job is not None
    return t, doc, job


def row(owner, jid):
    return owner.execute("SELECT status, attempts, locked_by, finished_at, last_error, EXTRACT(EPOCH FROM (run_after - now()))::float8 AS delay FROM jobs WHERE id = %s", (jid,)).fetchone()


def fail(worker_conn, job, **kw):
    return fail_job(worker_conn, job, kw.pop("worker", "w-1"), "boom", base=5.0, cap=900.0, **kw)


def test_permanent_error_fails_immediately(seed, worker_conn, owner, q):
    t, doc, job = claimed(seed, worker_conn)
    tr = fail(worker_conn, job, retryable=False)
    assert tr.status == "failed" and not tr.will_retry
    r = row(owner, job.id)
    assert r["status"] == "failed" and r["finished_at"] and r["locked_by"] is None and r["last_error"] == "boom"
    assert q(t, "SELECT status FROM documents WHERE id = %s", (doc,))[0]["status"] == "failed"
    assert q(t, "SELECT status FROM document_index_status WHERE document_id = %s", (doc,))[0]["status"] == "failed"


def test_retryable_error_requeues_with_backoff(seed, worker_conn, owner, q):
    t, doc, job = claimed(seed, worker_conn)
    tr = fail(worker_conn, job, retryable=True)
    assert tr.status == "queued" and tr.will_retry and tr.attempts == 1
    r = row(owner, job.id)
    assert r["status"] == "queued" and r["finished_at"] is None and r["locked_by"] is None
    assert 2.0 < r["delay"] < 8.0  # attempt 1: about 5s, jittered x0.5..x1.5
    idx = q(t, "SELECT status, error FROM document_index_status WHERE document_id = %s", (doc,))[0]
    assert idx["status"] == "queued" and "Attempt 1 of 5 failed" in idx["error"] and "Retrying" in idx["error"]
    assert q(t, "SELECT status FROM documents WHERE id = %s", (doc,))[0]["status"] != "failed"
    assert claim_job(worker_conn, "w-2", workspace_ids=[t.ws]) is None  # not due yet


@pytest.mark.parametrize("attempts,low,high", [(1, 2.5, 7.5), (2, 5, 15), (3, 10, 30), (6, 80, 240), (30, 450, 1350)])
def test_backoff_doubles_and_is_capped(seed, worker_conn, owner, attempts, low, high):
    t, doc, job = claimed(seed, worker_conn, attempts=attempts, max_attempts=100)
    fail(worker_conn, job, retryable=True)
    assert low - 0.5 <= row(owner, job.id)["delay"] <= high + 0.5


def test_retryable_error_with_no_attempts_left_is_dead(seed, worker_conn, owner, q):
    t, doc, job = claimed(seed, worker_conn, attempts=5, max_attempts=5)
    tr = fail(worker_conn, job, retryable=True)
    assert tr.status == "dead"
    assert row(owner, job.id)["status"] == "dead" and row(owner, job.id)["finished_at"]
    assert q(t, "SELECT status FROM documents WHERE id = %s", (doc,))[0]["status"] == "failed"


def test_a_worker_that_lost_the_job_changes_nothing(seed, worker_conn, owner, q):
    t, doc, job = claimed(seed, worker_conn)
    assert fail(worker_conn, job, retryable=False, worker="w-intruder") is None
    assert row(owner, job.id)["status"] == "running" and row(owner, job.id)["locked_by"] == "w-1"
    assert q(t, "SELECT status FROM documents WHERE id = %s", (doc,))[0]["status"] == "uploaded"
    assert q(t, "SELECT status, error FROM document_index_status WHERE document_id = %s", (doc,))[0] == {"status": "queued", "error": None}


def test_release_gives_the_attempt_back(seed, worker_conn, owner):
    t, doc, job = claimed(seed, worker_conn)
    assert owner.execute("SELECT attempts FROM jobs WHERE id = %s", (job.id,)).fetchone()["attempts"] == 1
    assert release_job(worker_conn, job, "w-other", "x") is False
    assert release_job(worker_conn, job, "w-1", "shutting down") is True
    r = row(owner, job.id)
    assert r["status"] == "queued" and r["attempts"] == 0 and r["locked_by"] is None and r["delay"] <= 0.1
    again = claim_job(worker_conn, "w-2", workspace_ids=[t.ws])
    assert again.id == job.id and again.attempts == 1
