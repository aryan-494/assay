import time

import pytest

from evalrag_ai.db.tenant import connect
from evalrag_ai.worker.heartbeat import Heartbeat
from evalrag_ai.worker.main import run_worker
from evalrag_ai.worker.queue import claim_job
from helpers.env import get_env

pytestmark = pytest.mark.integration
BODY = ("A reasonably long sentence about retrieval. " * 30).encode()


def test_loop_processes_everything_then_exits(seed, settings, deps, owner, q):
    t = seed.tenant()
    jobs = [seed.document(t, BODY + str(i).encode())[1] for i in range(4)]
    assert run_worker(settings, deps, once=True, worker_id="w-loop", workspace_ids=[t.ws]) == 4
    rows = owner.execute("SELECT status, locked_by FROM jobs WHERE id = ANY(%s)", (jobs,)).fetchall()
    assert {r["status"] for r in rows} == {"succeeded"}
    assert {d["status"] for d in q(t, "SELECT status FROM documents WHERE workspace_id = %s", (t.ws,))} == {"ready"}
    assert run_worker(settings, deps, once=True, workspace_ids=[t.ws]) == 0


def test_two_workers_share_the_queue_without_overlap(seed, settings, deps, owner):
    import threading

    t = seed.tenant()
    jobs = [seed.document(t, BODY + str(i).encode())[1] for i in range(10)]
    counts: dict[str, int] = {}

    def go(name):
        counts[name] = run_worker(settings, deps, once=True, worker_id=name, workspace_ids=[t.ws])

    ths = [threading.Thread(target=go, args=(n,)) for n in ("w-a", "w-b")]
    [x.start() for x in ths]
    [x.join() for x in ths]
    assert sum(counts.values()) == 10
    rows = owner.execute("SELECT status, attempts FROM jobs WHERE id = ANY(%s)", (jobs,)).fetchall()
    assert all(r["status"] == "succeeded" and r["attempts"] == 1 for r in rows)


def test_heartbeat_refreshes_running_job(seed, owner, worker_conn):
    t = seed.tenant()
    _, job = seed.document(t, b"x")
    claimed = claim_job(worker_conn, "w-hb", workspace_ids=[t.ws])
    owner.execute("UPDATE jobs SET heartbeat_at = now() - interval '5 minutes' WHERE id = %s", (job,))
    hb = Heartbeat(get_env("DATABASE_URL_WORKER"), "w-hb", 0.1)
    hb.start(claimed.id)
    time.sleep(0.6)
    hb.stop()
    age = owner.execute("SELECT extract(epoch FROM now() - heartbeat_at) a FROM jobs WHERE id = %s", (job,)).fetchone()["a"]
    assert age < 2
