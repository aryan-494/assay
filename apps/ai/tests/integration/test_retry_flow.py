"""The handler's failure routing: retry, dead, permanent, lost ownership, shutdown."""
import psycopg
import pytest

from evalrag_ai.ingestion.errors import EmbeddingError, OwnershipLost, ShutdownRequested, StorageError
from evalrag_ai.worker.handlers.ingest_document import run_ingest_job
from evalrag_ai.worker.queue import claim_job

pytestmark = pytest.mark.integration
BODY = ("A reasonably long sentence about retrying work safely. " * 30).encode()


def run(conn, deps, t, worker="w-test"):
    job = claim_job(conn, worker, workspace_ids=[t.ws])
    assert job is not None
    return run_ingest_job(conn, job, worker, deps), job


def jobrow(owner, jid):
    return owner.execute("SELECT status, attempts, locked_by, last_error FROM jobs WHERE id = %s", (jid,)).fetchone()


def due(owner, jid):
    owner.execute("UPDATE jobs SET run_after = now() WHERE id = %s", (jid,))


def raising(exc):
    def hook():
        raise exc
    return hook


def test_transient_provider_error_retries_then_succeeds(seed, worker_conn, deps, embedder, owner, q):
    t = seed.tenant()
    doc, jid = seed.document(t, BODY)
    embedder.before = raising(EmbeddingError("Gemini embeddings request failed after 4 attempts (HTTP 503).", retryable=True))
    outcome, _ = run(worker_conn, deps, t)
    assert outcome == "retrying"
    assert jobrow(owner, jid)["status"] == "queued" and jobrow(owner, jid)["attempts"] == 1
    assert q(t, "SELECT count(*) n FROM chunks WHERE document_id = %s", (doc,))[0]["n"] == 0
    assert claim_job(worker_conn, "w-test", workspace_ids=[t.ws]) is None  # waiting out the backoff

    embedder.before = None  # the outage is over
    due(owner, jid)
    outcome, job = run(worker_conn, deps, t)
    assert outcome == "succeeded" and job.attempts == 2
    assert q(t, "SELECT status, error FROM documents WHERE id = %s", (doc,))[0] == {"status": "ready", "error": None}
    assert q(t, "SELECT status, error FROM document_index_status WHERE document_id = %s", (doc,))[0]["error"] is None  # old retry note cleared


def test_retries_end_in_dead_and_failed_document(seed, worker_conn, deps, embedder, owner, q):
    t = seed.tenant()
    doc, jid = seed.document(t, BODY)
    owner.execute("UPDATE jobs SET max_attempts = 3 WHERE id = %s", (jid,))
    embedder.before = raising(EmbeddingError("provider down", retryable=True))
    outcomes = []
    for _ in range(3):
        due(owner, jid)
        outcomes.append(run(worker_conn, deps, t)[0])
    assert outcomes == ["retrying", "retrying", "dead"]
    r = jobrow(owner, jid)
    assert r["status"] == "dead" and r["attempts"] == 3 and "provider down" in r["last_error"]
    d = q(t, "SELECT status, error FROM documents WHERE id = %s", (doc,))[0]
    assert d["status"] == "failed" and "provider down" in d["error"]
    assert claim_job(worker_conn, "w-test", workspace_ids=[t.ws]) is None  # dead jobs are never claimed again


def test_permanent_error_is_not_retried(seed, worker_conn, deps, embedder, owner):
    t = seed.tenant()
    doc, jid = seed.document(t, BODY)
    embedder.before = raising(EmbeddingError("API key not valid", retryable=False))
    assert run(worker_conn, deps, t)[0] == "failed"
    assert jobrow(owner, jid)["status"] == "failed" and jobrow(owner, jid)["attempts"] == 1


def test_storage_outage_is_retried_but_missing_object_is_not(seed, worker_conn, deps, store_down, owner):
    t = seed.tenant()
    doc, jid = seed.document(t, BODY)
    store_down(StorageError("Could not reach object storage (EndpointConnectionError).", retryable=True))
    assert run(worker_conn, deps, t)[0] == "retrying"
    t2 = seed.tenant()
    _, jid2 = seed.document(t2, BODY, put=False)
    store_down(None)
    assert run(worker_conn, deps, t2)[0] == "failed" and jobrow(owner, jid2)["status"] == "failed"


def test_database_blip_inside_a_job_is_retryable(seed, worker_conn, deps, embedder, owner):
    t = seed.tenant()
    doc, jid = seed.document(t, BODY)
    embedder.before = raising(psycopg.OperationalError("server closed the connection unexpectedly"))
    assert run(worker_conn, deps, t)[0] == "retrying"
    assert "temporary infrastructure problem" in jobrow(owner, jid)["last_error"]  # no driver text leaks into the record


def test_unexpected_bug_is_not_retried(seed, worker_conn, deps, embedder, owner):
    t = seed.tenant()
    doc, jid = seed.document(t, BODY)
    embedder.before = raising(RuntimeError("bug"))
    assert run(worker_conn, deps, t)[0] == "failed"


def test_checkpoint_ownership_loss_writes_nothing(seed, worker_conn, deps, owner, q):
    t = seed.tenant()
    doc, jid = seed.document(t, BODY)
    deps.checkpoint = raising(OwnershipLost())
    outcome, job = run(worker_conn, deps, t)
    assert outcome == "abandoned"
    assert jobrow(owner, jid)["status"] == "running"  # not ours to change; the new owner or the reaper decides
    assert q(t, "SELECT count(*) n FROM chunks WHERE document_id = %s", (doc,))[0]["n"] == 0
    assert q(t, "SELECT status FROM documents WHERE id = %s", (doc,))[0]["status"] != "failed"


def test_worker_that_was_reaped_mid_job_cannot_commit_or_fail_the_document(seed, worker_conn, deps, embedder, owner, q, conn2):
    """Worker A stalls; the reaper hands the job to worker B; A wakes up. A must write nothing, B finishes normally."""
    from evalrag_ai.worker.reaper import reap_stale_jobs

    t = seed.tenant()
    doc, jid = seed.document(t, BODY)

    def steal():
        owner.execute("UPDATE jobs SET heartbeat_at = now() - interval '5 minutes' WHERE id = %s", (jid,))
        assert reap_stale_jobs(conn2, stale_after=60, base=0.001, cap=1, workspace_ids=[t.ws])
        due(owner, jid)
        assert claim_job(conn2, "w-b", workspace_ids=[t.ws]).id == jid

    embedder.before = steal
    outcome, _ = run(worker_conn, deps, t, worker="w-a")
    assert outcome == "abandoned"
    r = jobrow(owner, jid)
    assert r["status"] == "running" and r["locked_by"] == "w-b" and r["attempts"] == 2
    assert q(t, "SELECT count(*) n FROM chunks WHERE document_id = %s", (doc,))[0]["n"] == 0
    assert q(t, "SELECT status FROM documents WHERE id = %s", (doc,))[0]["status"] != "failed"

    embedder.before = None
    job_b = type("J", (), {})  # worker B continues with the job it claimed
    from evalrag_ai.worker.queue import Job
    b = Job(jid, t.ws, "ingest_document", owner.execute("SELECT payload FROM jobs WHERE id = %s", (jid,)).fetchone()["payload"], 2, 5)
    assert run_ingest_job(conn2, b, "w-b", deps) == "succeeded"
    assert q(t, "SELECT status FROM documents WHERE id = %s", (doc,))[0]["status"] == "ready"


def test_shutdown_releases_the_job_without_using_an_attempt(seed, worker_conn, deps, owner, q):
    t = seed.tenant()
    doc, jid = seed.document(t, BODY)
    deps.checkpoint = raising(ShutdownRequested())
    outcome, _ = run(worker_conn, deps, t)
    assert outcome == "released"
    r = jobrow(owner, jid)
    assert r["status"] == "queued" and r["attempts"] == 0 and r["locked_by"] is None
    assert q(t, "SELECT count(*) n FROM chunks WHERE document_id = %s", (doc,))[0]["n"] == 0
    deps.checkpoint = lambda: None
    assert run(worker_conn, deps, t)[0] == "succeeded"  # another worker picks it up immediately


def test_last_checkpoint_before_persist_stops_the_write(seed, worker_conn, deps, owner, q):
    """Shutdown arriving during the embedding call must be honoured before anything is written."""
    t = seed.tenant()
    doc, jid = seed.document(t, BODY)
    calls = []

    def last_one_raises():
        calls.append(1)
        if len(calls) == 4:  # phase 1, download, parse/store, embed -> the fourth is the one right before persisting
            raise ShutdownRequested()

    deps.checkpoint = last_one_raises
    outcome, _ = run(worker_conn, deps, t)
    assert len(calls) == 4 and outcome == "released"
    assert jobrow(owner, jid)["status"] == "queued"
    assert q(t, "SELECT count(*) n FROM chunks WHERE document_id = %s", (doc,))[0]["n"] == 0
