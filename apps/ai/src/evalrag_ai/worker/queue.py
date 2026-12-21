"""Job queue SQL (blueprint 5.5). Day 5 covers claiming and finishing; reaping and backoff come with Day 6."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import psycopg

# A MATERIALIZED CTE keeps Postgres from re-evaluating the LIMIT 1 subquery per row, which can otherwise
# hand one job to two workers under concurrency.
CLAIM_SQL = """
WITH next AS MATERIALIZED (
  SELECT id FROM jobs
  WHERE status = 'queued' AND run_after <= now() AND type = ANY(%(types)s)
    AND (%(workspaces)s::uuid[] IS NULL OR workspace_id = ANY(%(workspaces)s::uuid[]))
  ORDER BY created_at
  FOR UPDATE SKIP LOCKED
  LIMIT 1
)
UPDATE jobs SET status = 'running', locked_by = %(worker)s, locked_at = now(),
                heartbeat_at = now(), attempts = attempts + 1
FROM next
WHERE jobs.id = next.id
RETURNING jobs.id, jobs.workspace_id, jobs.type, jobs.payload, jobs.attempts, jobs.max_attempts
"""

FINISH_SQL = """
UPDATE jobs SET status = %(status)s, last_error = %(error)s, finished_at = now(), locked_by = NULL, locked_at = NULL
WHERE id = %(id)s AND status = 'running' AND locked_by = %(worker)s
"""


@dataclass(frozen=True, slots=True)
class Job:
    id: UUID
    workspace_id: UUID | None
    type: str
    payload: dict[str, Any]
    attempts: int
    max_attempts: int


def claim_job(
    conn: psycopg.Connection, worker_id: str, types: tuple[str, ...] = ("ingest_document",),
    workspace_ids: Sequence[UUID] | None = None,
) -> Job | None:
    """Atomically take the oldest due job of the given types, or None. Safe with any number of concurrent workers.

    `workspace_ids` restricts the worker to those workspaces (tests use it so they never touch real queued jobs;
    it also allows dedicated per-tenant workers). None, the default, claims across all workspaces.
    """
    params = {"types": list(types), "worker": worker_id, "workspaces": list(workspace_ids) if workspace_ids is not None else None}
    with conn.transaction():
        row = conn.execute(CLAIM_SQL, params).fetchone()
    return Job(**row) if row else None


def finish_job(conn: psycopg.Connection, job: Job, worker_id: str, status: str, error: str | None = None) -> bool:
    """Move a running job to a terminal state. Returns False when this worker no longer owns it."""
    cur = conn.execute(FINISH_SQL, {"status": status, "error": (error or None) and error[:1000], "id": job.id, "worker": worker_id})
    return cur.rowcount == 1
