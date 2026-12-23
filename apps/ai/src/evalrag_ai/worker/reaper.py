"""Stale-job reaper: recovers jobs whose worker crashed, was killed, or lost its connection.

A healthy worker refreshes `jobs.heartbeat_at` every few seconds. A `running` job whose heartbeat is older than
`stale_after` has no live owner. It is treated like a retryable failure: requeued with backoff while attempts remain,
`dead` once they are used up (so a job that kills every worker cannot loop forever; each claim already cost an attempt).

Every worker may run this. Rows are taken with FOR UPDATE SKIP LOCKED, so two reapers never handle the same job.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

import psycopg

from evalrag_ai.core.logging import kv
from evalrag_ai.worker.lifecycle import _apply_document_state, _in_tx, _transition

log = logging.getLogger(__name__)

FIND_STALE_SQL = """
SELECT id, workspace_id, locked_by, EXTRACT(EPOCH FROM (now() - COALESCE(heartbeat_at, locked_at, created_at)))::float8 AS silent_for
FROM jobs
WHERE status = 'running' AND type = ANY(%(types)s)
  AND COALESCE(heartbeat_at, locked_at, created_at) < now() - make_interval(secs => %(stale)s)
  AND (%(workspaces)s::uuid[] IS NULL OR workspace_id = ANY(%(workspaces)s::uuid[]))
ORDER BY COALESCE(heartbeat_at, locked_at, created_at)
FOR UPDATE SKIP LOCKED
LIMIT 1
"""


@dataclass(frozen=True, slots=True)
class Reaped:
    job_id: UUID
    status: str  # 'queued' (will retry) or 'dead'
    attempts: int
    max_attempts: int
    silent_for: float
    previous_owner: str | None


def reap_stale_jobs(
    conn: psycopg.Connection, *, stale_after: float, base: float, cap: float, limit: int = 20,
    types: tuple[str, ...] = ("ingest_document",), workspace_ids: Sequence[UUID] | None = None,
) -> list[Reaped]:
    reaped: list[Reaped] = []
    for _ in range(limit):
        with conn.transaction():  # one job per transaction: the row lock is held until its state is fully updated
            row = conn.execute(
                FIND_STALE_SQL, {"types": list(types), "stale": stale_after, "workspaces": list(workspace_ids) if workspace_ids is not None else None}
            ).fetchone()
            if row is None:
                break
            message = f"The worker stopped responding (no heartbeat for {row['silent_for']:.0f}s)."
            with _in_tx(conn, row["workspace_id"]):
                t = _transition(conn, row["id"], owner=None, retryable=True, error=message, base=base, cap=cap)
                if t is None:  # cannot happen while the row is locked; skip defensively
                    continue
                _apply_document_state(conn, t, message)
        reaped.append(Reaped(t.job_id, t.status, t.attempts, t.max_attempts, row["silent_for"], row["locked_by"]))
        log.warning(
            "stale job reaped "
            + kv(job=t.job_id, action="retry" if t.will_retry else "dead", attempt=f"{t.attempts}/{t.max_attempts}",
                 silent_s=round(row["silent_for"]), previous_worker=row["locked_by"])
        )
    return reaped
