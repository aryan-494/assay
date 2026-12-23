"""Job state transitions for failure, retry and release (Day 6). One place, so the rules are easy to read and test.

                 claim (attempts + 1)
   queued ───────────────────────────────▶ running ──▶ succeeded            (handler, same tx as the data)
     ▲                                        │   └──▶ canceled             (document deleted)
     │ retryable error, attempts < max        │
     │ (run_after = now + backoff)            ├──▶ failed   permanent error: retrying cannot help
     └────────────────────────────────────────┤
                                              └──▶ dead     retryable error but attempts == max_attempts

   The reaper applies the same rules to a `running` job whose heartbeat stopped (the worker is gone).
   A job released during shutdown goes back to `queued` and gets its attempt back.

Every transition checks `locked_by` (or, for the reaper, holds the row lock), so a worker that lost its job can never
overwrite what happened since. Document and index status move in the SAME transaction as the job row.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID

import psycopg

from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.worker.queue import Job

# attempts is already incremented by the claim, so the first failure (attempts=1) waits about `base` seconds, then 2x, 4x...
# Jitter (x0.5 to x1.5) keeps many jobs that failed together from retrying together.
TRANSITION_SQL = """
UPDATE jobs SET
  status      = CASE WHEN NOT %(retryable)s THEN 'failed' WHEN attempts >= max_attempts THEN 'dead' ELSE 'queued' END,
  run_after   = CASE WHEN %(retryable)s AND attempts < max_attempts
                     THEN now() + LEAST(%(cap)s::float8, %(base)s::float8 * power(2, attempts - 1)) * (0.5 + random()) * interval '1 second'
                     ELSE run_after END,
  finished_at = CASE WHEN %(retryable)s AND attempts < max_attempts THEN NULL ELSE now() END,
  last_error  = %(error)s, locked_by = NULL, locked_at = NULL
WHERE id = %(id)s AND status = 'running' AND (%(owner)s::text IS NULL OR locked_by = %(owner)s::text)
RETURNING id, workspace_id, payload, status, attempts, max_attempts,
          GREATEST(0, EXTRACT(EPOCH FROM (run_after - now())))::float8 AS delay_seconds
"""

RELEASE_SQL = """
UPDATE jobs SET status = 'queued', attempts = GREATEST(attempts - 1, 0), run_after = now(),
                locked_by = NULL, locked_at = NULL, last_error = %(error)s
WHERE id = %(id)s AND status = 'running' AND locked_by = %(owner)s
"""


@dataclass(frozen=True, slots=True)
class Transition:
    job_id: UUID
    status: str  # 'queued' (retry scheduled) | 'failed' | 'dead'
    attempts: int
    max_attempts: int
    delay_seconds: float
    workspace_id: UUID | None
    payload: dict[str, Any]

    @property
    def will_retry(self) -> bool:
        return self.status == "queued"


def payload_ids(payload: dict[str, Any] | None, workspace_id: UUID | None) -> tuple[UUID, UUID] | None:
    """(documentId, indexConfigId) when the payload is valid, else None. Never raises."""
    try:
        p = payload or {}
        if workspace_id is None or ("workspaceId" in p and UUID(str(p["workspaceId"])) != workspace_id):
            return None
        return UUID(str(p["documentId"])), UUID(str(p["indexConfigId"]))
    except (KeyError, ValueError, TypeError):
        return None


def _transition(conn: psycopg.Connection, job_id: UUID, *, owner: str | None, retryable: bool, error: str, base: float, cap: float) -> Transition | None:
    row = conn.execute(
        TRANSITION_SQL, {"id": job_id, "owner": owner, "retryable": retryable, "error": error[:1000], "base": base, "cap": cap}
    ).fetchone()
    if row is None:
        return None
    return Transition(row["id"], row["status"], row["attempts"], row["max_attempts"], row["delay_seconds"], row["workspace_id"], row["payload"])


def _apply_document_state(conn: psycopg.Connection, t: Transition, message: str) -> None:
    """Mirror the job outcome on the document. Runs inside a tenant transaction."""
    ids = payload_ids(t.payload, t.workspace_id)
    if ids is None:
        return
    doc_id, cfg_id = ids
    if t.will_retry:
        note = f"Attempt {t.attempts} of {t.max_attempts} failed: {message} Retrying in about {t.delay_seconds:.0f}s."
        conn.execute(
            "UPDATE document_index_status SET status = 'queued', error = %s, updated_at = now() WHERE document_id = %s AND index_config_id = %s",
            (note[:1000], doc_id, cfg_id),
        )
        return
    conn.execute(
        "UPDATE document_index_status SET status = 'failed', error = %s, updated_at = now() WHERE document_id = %s AND index_config_id = %s",
        (message[:1000], doc_id, cfg_id),
    )
    # Show the document as failed unless another recipe has already made it usable.
    conn.execute(
        """UPDATE documents SET status = 'failed', error = %s
           WHERE id = %s AND deleted_at IS NULL
             AND NOT EXISTS (SELECT 1 FROM document_index_status s WHERE s.document_id = documents.id AND s.status = 'ready')""",
        (message[:1000], doc_id),
    )


def _in_tx(conn: psycopg.Connection, workspace_id: UUID | None):
    return tenant_tx(conn, workspace_id) if workspace_id is not None else conn.transaction()


def fail_job(conn: psycopg.Connection, job: Job, worker_id: str, message: str, *, retryable: bool, base: float, cap: float) -> Transition | None:
    """Record a failed attempt: schedule a retry, or end the job as failed/dead.

    Returns None when this worker no longer owns the job. In that case NOTHING is written, so a stale worker cannot
    mark a document failed while another worker is processing it.
    """
    with _in_tx(conn, job.workspace_id):
        t = _transition(conn, job.id, owner=worker_id, retryable=retryable, error=message, base=base, cap=cap)
        if t is not None:
            _apply_document_state(conn, t, message)
    return t


def release_job(conn: psycopg.Connection, job: Job, worker_id: str, message: str) -> bool:
    """Give a job back without counting the attempt (used when the worker is shutting down). False if not owned."""
    with _in_tx(conn, job.workspace_id):
        cur = conn.execute(RELEASE_SQL, {"id": job.id, "owner": worker_id, "error": message[:1000]})
        if cur.rowcount != 1:
            return False
        ids = payload_ids(job.payload, job.workspace_id)
        if ids:
            conn.execute(
                "UPDATE document_index_status SET status = 'queued', updated_at = now() WHERE document_id = %s AND index_config_id = %s",
                ids,
            )
    return True
