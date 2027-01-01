"""Worker entrypoint:  python -m evalrag_ai.worker.main [--once] [--max-jobs N]

Each loop iteration: (every REAPER_INTERVAL_SECONDS) recover stale jobs, then claim and process one job.
A dropped database connection is retried with backoff instead of killing the process.
SIGTERM/SIGINT: finish the current job, then exit (see worker/shutdown.py).
"""
from __future__ import annotations

import argparse
import dataclasses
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
from evalrag_ai.ingestion.errors import OwnershipLost, ShutdownRequested
from evalrag_ai.providers.embeddings import build_embedding_provider
from evalrag_ai.providers.llm import LLMConfigError
from evalrag_ai.storage import ObjectStore, S3Settings
from evalrag_ai.worker.handlers.ingest_document import Deps, run_ingest_job
from evalrag_ai.worker.heartbeat import Heartbeat
from evalrag_ai.worker.queue import Job, claim_job
from evalrag_ai.worker.reaper import reap_stale_jobs
from evalrag_ai.worker.shutdown import ShutdownState

log = logging.getLogger("evalrag_ai.worker")

Handler = Callable[[psycopg.Connection, Job, str, Deps], str]
HANDLERS: dict[str, Handler] = {"ingest_document": run_ingest_job}
_DB_ERRORS = (psycopg.OperationalError, psycopg.InterfaceError)


def default_worker_id() -> str:
    return f"worker-{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"


def _make_checkpoint(heartbeat: Heartbeat, shutdown: ShutdownState) -> Callable[[], None]:
    def checkpoint() -> None:
        if heartbeat.lost:
            raise OwnershipLost
        if shutdown.release.is_set():
            raise ShutdownRequested

    return checkpoint


def handlers_for(deps: Deps) -> dict[str, Handler]:
    """Job types this worker claims. `generate_testset` only when generation models are configured (opt-in, it spends model calls)."""
    handlers = dict(HANDLERS)
    if deps.testgen is not None:
        from evalrag_ai.testgen.handler import run_testgen_job

        handlers["generate_testset"] = run_testgen_job
    return handlers


def run_worker(
    settings: WorkerSettings, deps: Deps, *, once: bool = False, max_jobs: int | None = None,
    worker_id: str | None = None, workspace_ids: Sequence[UUID] | None = None,
    sleep: Callable[[float], None] | None = None, shutdown: ShutdownState | None = None,
    handlers: dict[str, Handler] | None = None,
) -> int:
    """Process jobs until the queue is empty (`once`), `max_jobs` is reached, shutdown is requested, or forever.

    Returns the number of jobs handled. `workspace_ids` limits the worker (and its reaper) to those workspaces.
    """
    worker_id = worker_id or settings.worker_id or default_worker_id()
    shutdown = shutdown or ShutdownState(settings.shutdown_grace_seconds)
    idle = sleep or (lambda seconds: shutdown.stop.wait(seconds))
    url = settings.database_url_worker.get_secret_value()
    heartbeat = Heartbeat(url, worker_id, settings.heartbeat_interval_seconds)
    handlers = handlers if handlers is not None else handlers_for(deps)
    types = tuple(handlers)
    conn: psycopg.Connection | None = None
    handled = db_failures = 0
    last_reap = float("-inf")
    log.info("worker started " + kv(worker=worker_id, types=",".join(types), embedding=deps.embedder.model_key, bucket=settings.s3_bucket))
    try:
        while (max_jobs is None or handled < max_jobs) and not shutdown.stop.is_set():
            try:
                if conn is None or conn.closed:
                    conn = connect(url)
                if time.monotonic() - last_reap >= settings.reaper_interval_seconds:
                    reap_stale_jobs(
                        conn, stale_after=settings.stale_job_seconds, base=settings.retry_base_seconds, cap=settings.retry_max_seconds,
                        limit=settings.reaper_batch_size, types=types, workspace_ids=workspace_ids,
                    )
                    last_reap = time.monotonic()
                job = claim_job(conn, worker_id, types, workspace_ids)
                if db_failures:  # only a query that really worked proves the database is back
                    log.info("database connection restored " + kv(after_failures=db_failures))
                    db_failures = 0
            except _DB_ERRORS as exc:
                db_failures += 1
                delay = min(30.0, 2.0 ** min(db_failures, 5))
                log.error("database unavailable " + kv(failures=db_failures, retry_in_s=delay, error=type(exc).__name__))
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                conn = None
                if once and db_failures >= 3:
                    raise
                idle(delay)
                continue

            if job is None:
                if once:
                    break
                idle(settings.worker_poll_interval_seconds)
                continue

            log.info("job claimed " + kv(job=job.id, type=job.type, attempt=f"{job.attempts}/{job.max_attempts}"))
            job_deps = dataclasses.replace(deps, checkpoint=_make_checkpoint(heartbeat, shutdown))
            heartbeat.start(job.id)
            try:
                outcome = handlers[job.type](conn, job, worker_id, job_deps)
            finally:
                heartbeat.stop()
            log.info("job handled " + kv(job=job.id, outcome=outcome))
            handled += 1
    finally:
        shutdown.cancel_timer()
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    log.info("worker stopped " + kv(worker=worker_id, jobs=handled, reason="shutdown" if shutdown.stop.is_set() else "done"))
    return handled


def _load_testgen():
    """Generation models, only when TESTGEN_ENABLED=true. Misconfiguration is fatal at startup, never a silent fallback."""
    from evalrag_ai.testgen.handler import load_testgen_models

    return load_testgen_models()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evalrag_ai.worker.main", description="Assay ingestion worker")
    parser.add_argument("--once", action="store_true", help="process the jobs that are due now, then exit")
    parser.add_argument("--max-jobs", type=int, default=None, help="stop after this many jobs")
    args = parser.parse_args(argv)
    setup_logging(os.environ.get("LOG_LEVEL", "INFO"))
    try:
        settings = load_settings()
        embedder = build_embedding_provider(settings)
        testgen = _load_testgen()
    except (SettingsError, LLMConfigError) as exc:
        print(exc, file=sys.stderr)
        return 1
    deps = Deps(settings, ObjectStore(S3Settings.from_worker(settings)), embedder, testgen=testgen)
    shutdown = ShutdownState(settings.shutdown_grace_seconds)
    shutdown.install_signal_handlers()
    run_worker(settings, deps, once=args.once, max_jobs=args.max_jobs, shutdown=shutdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
