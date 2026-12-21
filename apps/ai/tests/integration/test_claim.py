import threading
import uuid

import pytest

from evalrag_ai.db.tenant import connect
from evalrag_ai.worker.queue import claim_job, finish_job
from helpers.env import get_env

pytestmark = pytest.mark.integration


def test_claims_only_ingest_jobs_and_marks_running(seed, owner, worker_conn):
    t = seed.tenant()
    doc, job = seed.document(t, b"hello world")
    other = owner.execute(
        "INSERT INTO jobs (workspace_id, type, payload) VALUES (%s, 'run_eval', '{}') RETURNING id", (t.ws,)
    ).fetchone()["id"]
    claimed = claim_job(worker_conn, "w-1", workspace_ids=[t.ws])
    assert claimed and claimed.id == job and claimed.type == "ingest_document" and claimed.attempts == 1
    row = owner.execute("SELECT status, locked_by, locked_at, heartbeat_at FROM jobs WHERE id = %s", (job,)).fetchone()
    assert row["status"] == "running" and row["locked_by"] == "w-1" and row["locked_at"] and row["heartbeat_at"]
    assert claim_job(worker_conn, "w-1", workspace_ids=[t.ws]) is None  # nothing else of its type
    assert owner.execute("SELECT status FROM jobs WHERE id = %s", (other,)).fetchone()["status"] == "queued"


def test_oldest_first_and_future_jobs_are_skipped(seed, owner, worker_conn):
    t = seed.tenant()
    _, j1 = seed.document(t, b"one")
    _, j2 = seed.document(t, b"two")
    _, j3 = seed.document(t, b"three")
    owner.execute("UPDATE jobs SET run_after = now() + interval '1 hour' WHERE id = %s", (j2,))
    got = [claim_job(worker_conn, "w", workspace_ids=[t.ws]) for _ in range(3)]
    assert [g.id if g else None for g in got] == [j1, j3, None]


def test_concurrent_workers_never_share_a_job(seed, owner):
    t = seed.tenant()
    jobs = {seed.document(t, f"document number {i}".encode())[1] for i in range(24)}
    claimed: list[uuid.UUID] = []
    lock = threading.Lock()
    errors: list[Exception] = []

    def work(n: int):
        try:
            conn = connect(get_env("DATABASE_URL_WORKER"))
            while (job := claim_job(conn, f"w-{n}", workspace_ids=[t.ws])) is not None:
                with lock:
                    claimed.append(job.id)
            conn.close()
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    [x.start() for x in threads]
    [x.join() for x in threads]
    assert not errors
    assert len(claimed) == len(set(claimed)) == 24 and set(claimed) == jobs
    attempts = owner.execute("SELECT DISTINCT attempts FROM jobs WHERE id = ANY(%s)", (list(jobs),)).fetchall()
    assert attempts == [{"attempts": 1}]


def test_finish_requires_ownership(seed, worker_conn):
    t = seed.tenant()
    _, job = seed.document(t, b"x")
    claimed = claim_job(worker_conn, "w-a", workspace_ids=[t.ws])
    assert finish_job(worker_conn, claimed, "w-b", "succeeded") is False  # someone else's job
    assert finish_job(worker_conn, claimed, "w-a", "succeeded") is True
    assert finish_job(worker_conn, claimed, "w-a", "succeeded") is False  # already terminal
