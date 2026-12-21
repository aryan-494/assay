"""Worker entrypoint:  python -m evalrag_ai.worker.main [--once] [--max-jobs N]

Day 5 scope: claim `ingest_document` jobs and process them one at a time.
Not in this file yet (Day 6): reaping stale jobs, retry with backoff, graceful shutdown, crash recovery.
"""
from __future__ import annotations

import argparse
import logging
import os
import socket
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from uuid import UUID

import psycopg

from evalrag_ai.core.config import SettingsError, WorkerSettings, load_settings
from evalrag_ai.core.logging import kv, setup_logging
from evalrag_ai.db.tenant import connect
from evalrag_ai.providers.embeddings import build_embedding_provider
from evalrag_ai.storage import ObjectStore, S3Settings
from evalrag_ai.worker.handlers.ingest_document import Deps, run_ingest_job
from evalrag_ai.worker.heartbeat import Heartbeat
from evalrag_ai.worker.queue import Job, claim_job

log = logging.getLogger("evalrag_ai.worker")

Handler = Callable[[psycopg.Connection, Job, str, Deps], str]
HANDLERS: dict[str, Handler] = {"ingest_document": run_ingest_job}


def default_worker_id() -> str:
    return f"worker-{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"


def run_worker(
    settings: WorkerSettings, deps: Deps, *, once: bool = False, max_jobs: int | None = None,
    worker_id: str | None = None, workspace_ids: Sequence[UUID] | None = None, sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Process jobs until the queue is empty (`once`), `max_jobs` is reached, or forever. Returns jobs processed."""
    worker_id = worker_id or settings.worker_id or default_worker_id()
    url = settings.database_url_worker.get_secret_value()
    conn = connect(url)
    heartbeat = Heartbeat(url, worker_id, settings.heartbeat_interval_seconds)
    processed = 0
    log.info("worker started " + kv(worker=worker_id, types=",".join(HANDLERS), embedding=deps.embedder.model_key, bucket=settings.s3_bucket))
    try:
        while max_jobs is None or processed < max_jobs:
            job = claim_job(conn, worker_id, tuple(HANDLERS), workspace_ids)
            if job is None:
                if once:
                    break
                sleep(settings.worker_poll_interval_seconds)
                continue
            log.info("job claimed " + kv(job=job.id, type=job.type, attempt=job.attempts))
            heartbeat.start(job.id)
            try:
                HANDLERS[job.type](conn, job, worker_id, deps)
            finally:
                heartbeat.stop()
            processed += 1
    finally:
        conn.close()
    return processed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evalrag_ai.worker.main", description="Assay ingestion worker")
    parser.add_argument("--once", action="store_true", help="process the jobs that are queued now, then exit")
    parser.add_argument("--max-jobs", type=int, default=None, help="stop after this many jobs")
    args = parser.parse_args(argv)
    setup_logging(os.environ.get("LOG_LEVEL", "INFO"))
    try:
        settings = load_settings()
        embedder = build_embedding_provider(settings)
    except SettingsError as exc:
        print(exc, file=sys.stderr)
        return 1
    deps = Deps(settings, ObjectStore(S3Settings.from_worker(settings)), embedder)
    try:
        n = run_worker(settings, deps, once=args.once, max_jobs=args.max_jobs)
    except KeyboardInterrupt:
        return 0
    log.info("worker finished " + kv(jobs=n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
