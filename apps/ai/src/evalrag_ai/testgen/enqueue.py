"""Create (or find) the synthetic dataset and enqueue one `generate_testset` job for it.

Idempotent: while a job for the dataset is queued or running, enqueueing again returns that job (jobs.dedupe_key is unique
for active jobs), so a double click or a retried request never starts two generators.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.testgen.errors import DatasetUnavailable, TestgenPayloadError
from evalrag_ai.testgen.params import TestsetParams


@dataclass(frozen=True, slots=True)
class Enqueued:
    job_id: UUID
    dataset_id: UUID
    created_job: bool
    created_dataset: bool


def enqueue_generate_testset(
    conn: psycopg.Connection, workspace_id: UUID, requested_by: UUID, dataset_name: str, params: dict[str, Any], *, max_attempts: int = 5,
) -> Enqueued:
    name = (dataset_name or "").strip()
    if not 1 <= len(name) <= 120:
        raise TestgenPayloadError("The dataset name must be 1 to 120 characters.")
    with tenant_tx(conn, workspace_id):
        member = conn.execute("SELECT 1 FROM workspace_members WHERE workspace_id = %s AND user_id = %s AND role IN ('owner','admin','member')", (workspace_id, requested_by)).fetchone()
        if member is None:
            raise TestgenPayloadError("The requesting user may not start generation in this workspace.")
        row = conn.execute("SELECT id, kind, frozen_at FROM eval_datasets WHERE workspace_id = %s AND name = %s", (workspace_id, name)).fetchone()
        created_dataset = row is None
        if row is None:
            row = conn.execute(
                "INSERT INTO eval_datasets (workspace_id, name, description, kind, created_by) VALUES (%s, %s, %s, 'synthetic', %s) RETURNING id, kind, frozen_at",
                (workspace_id, name, "Generated candidate cases; pending human review.", requested_by),
            ).fetchone()
        if row["kind"] != "synthetic" or row["frozen_at"] is not None:
            raise DatasetUnavailable("That dataset is not an open synthetic dataset.")
        dataset_id: UUID = row["id"]
        payload = {**params, "workspaceId": str(workspace_id), "datasetId": str(dataset_id), "requestedBy": str(requested_by)}
        TestsetParams.from_payload(payload, workspace_id)  # validate NOW, so a bad request fails before it becomes a job
        recipe = conn.execute("SELECT 1 FROM index_configs WHERE id = %s", (payload.get("indexConfigId"),)).fetchone()
        if recipe is None:
            raise TestgenPayloadError("The index recipe does not exist in this workspace.")
        dedupe = f"generate_testset:{dataset_id}"
        job = conn.execute(
            """INSERT INTO jobs (workspace_id, type, payload, dedupe_key, max_attempts) VALUES (%s, 'generate_testset', %s, %s, %s)
               ON CONFLICT (dedupe_key) WHERE dedupe_key IS NOT NULL AND status IN ('queued','running') DO NOTHING RETURNING id""",
            (workspace_id, Jsonb(payload), dedupe, max_attempts),
        ).fetchone()
        created_job = job is not None
        if job is None:
            job = conn.execute("SELECT id FROM jobs WHERE dedupe_key = %s AND status IN ('queued','running')", (dedupe,)).fetchone()
    return Enqueued(job["id"], dataset_id, created_job, created_dataset)
