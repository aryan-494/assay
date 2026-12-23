"""run_worker: reaper in the loop, reconnect after a database failure, shutdown."""
import psycopg
import pytest

from evalrag_ai.worker import main as worker_main
from evalrag_ai.worker.admin import collect, render
from evalrag_ai.worker.main import run_worker
from evalrag_ai.worker.queue import claim_job
from evalrag_ai.worker.shutdown import ShutdownState

pytestmark = pytest.mark.integration
BODY = ("Worker reliability sentence repeated for chunking. " * 30).encode()


def test_loop_recovers_a_crashed_workers_job(seed, settings, deps, owner, q, worker_conn):
    t = seed.tenant()
    doc, jid = seed.document(t, BODY)
    assert claim_job(worker_conn, "w-dead", workspace_ids=[t.ws]).id == jid  # a worker took it, then vanished
    owner.execute("UPDATE jobs SET heartbeat_at = now() - interval '10 minutes' WHERE id = %s", (jid,))
    quick = settings.model_copy(update={"reaper_interval_seconds": 0.0})
    assert run_worker(quick, deps, once=True, workspace_ids=[t.ws], worker_id="w-new") == 0  # first pass: reaped, waiting out its backoff
    assert owner.execute("SELECT status FROM jobs WHERE id = %s", (jid,)).fetchone()["status"] == "queued"
    owner.execute("UPDATE jobs SET run_after = now() WHERE id = %s", (jid,))  # skip the wait
    assert run_worker(quick, deps, once=True, workspace_ids=[t.ws], worker_id="w-new") == 1
    assert owner.execute("SELECT status, attempts FROM jobs WHERE id = %s", (jid,)).fetchone() == {"status": "succeeded", "attempts": 2}
    assert q(t, "SELECT status FROM documents WHERE id = %s", (doc,))[0]["status"] == "ready"


def test_loop_survives_a_database_failure(seed, settings, deps, owner, monkeypatch):
    t = seed.tenant()
    _, jid = seed.document(t, BODY)
    real, calls = worker_main.claim_job, {"n": 0}

    def flaky(*a, **kw):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise psycopg.OperationalError("connection lost")
        return real(*a, **kw)

    monkeypatch.setattr(worker_main, "claim_job", flaky)
    sleeps: list[float] = []
    assert run_worker(settings, deps, once=True, workspace_ids=[t.ws], sleep=sleeps.append) == 1
    assert sleeps == [2.0, 4.0]  # waited with growing delays, reconnected, carried on
    assert owner.execute("SELECT status FROM jobs WHERE id = %s", (jid,)).fetchone()["status"] == "succeeded"


def test_loop_gives_up_in_once_mode_if_the_database_stays_down(settings, deps, monkeypatch):
    monkeypatch.setattr(worker_main, "claim_job", lambda *a, **k: (_ for _ in ()).throw(psycopg.OperationalError("down")))
    with pytest.raises(psycopg.OperationalError):
        run_worker(settings, deps, once=True, sleep=lambda s: None)


def test_no_new_job_is_claimed_after_shutdown_is_requested(seed, settings, deps, owner):
    t = seed.tenant()
    _, jid = seed.document(t, BODY)
    sd = ShutdownState(30)
    sd.request("test")
    assert run_worker(settings, deps, workspace_ids=[t.ws], shutdown=sd) == 0
    sd.cancel_timer()
    assert owner.execute("SELECT status FROM jobs WHERE id = %s", (jid,)).fetchone()["status"] == "queued"


def test_shutdown_after_the_current_job_stops_the_loop(seed, settings, deps, embedder, owner):
    t = seed.tenant()
    ids = [seed.document(t, BODY + str(i).encode())[1] for i in range(3)]
    sd = ShutdownState(30)
    embedder.before = lambda: sd.request("SIGTERM during job 1")  # the signal arrives while a job runs
    assert run_worker(settings, deps, workspace_ids=[t.ws], shutdown=sd) == 1  # that job was finished, no more were claimed
    sd.cancel_timer()
    statuses = [r["status"] for r in owner.execute("SELECT status FROM jobs WHERE id = ANY(%s) ORDER BY created_at", (ids,)).fetchall()]
    assert statuses == ["succeeded", "queued", "queued"]


def test_admin_status_reports_the_queue(seed, worker_conn, owner):
    t = seed.tenant()
    _, a = seed.document(t, b"one")
    _, b = seed.document(t, b"two")
    owner.execute("UPDATE jobs SET status = 'dead', attempts = 5, last_error = 'provider down', finished_at = now() WHERE id = %s", (b,))
    info = collect(worker_conn, stale_after=60)
    text = render(info)
    assert any(r["status"] == "dead" for r in info["counts"]) and "provider down" in text and "Due now" in text
