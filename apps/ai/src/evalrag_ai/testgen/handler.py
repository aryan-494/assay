"""Handler for `generate_testset` jobs. Same contract as `run_ingest_job`: returns what happened to the job.

Transaction boundaries: database operations run in short tenant transactions (see store.py and llmcall.Ledger).
No transaction is held across a model, embedding or object-storage call. Call reservations serialize on the job row;
candidate writes lock the dataset and job rows, and accepted cases persist evidence and attempts atomically.

Outcomes: 'succeeded' (including a partial run that ended on a budget; the summary is in jobs.last_error), 'failed',
'retrying', 'dead', 'released', 'abandoned'. Progress is never lost: decided candidates are in testgen_attempts and
accepted cases in eval_cases, so a retry, a recovered stale job, or a new job for the same dataset resumes where it stopped.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import psycopg

from evalrag_ai.agent.config import load_generation_settings
from evalrag_ai.core.logging import kv
from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.ingestion.errors import IngestionError, OwnershipLost, ShutdownRequested
from evalrag_ai.providers.llm import ChatModel, LLMConfigError, LLMTimeout, LLMUnavailable
from evalrag_ai.testgen.errors import TestgenError
from evalrag_ai.testgen.generator import Runtime, TestsetGenerator
from evalrag_ai.testgen.params import TestsetParams
from evalrag_ai.testgen.settings import TestgenSettings, build_models, load_testgen_settings
from evalrag_ai.worker.handlers.ingest_document import Deps
from evalrag_ai.worker.lifecycle import fail_job, release_job
from evalrag_ai.worker.queue import Job, finish_job

log = logging.getLogger(__name__)
_TRANSIENT = (psycopg.OperationalError, psycopg.InterfaceError, TimeoutError, ConnectionError, LLMUnavailable, LLMTimeout)


@dataclass(frozen=True, slots=True)
class TestgenModels:
    __test__ = False
    generator: ChatModel
    critic: ChatModel
    settings: TestgenSettings


def load_testgen_models() -> TestgenModels | None:
    tg = load_testgen_settings()
    if not tg.testgen_enabled:
        return None
    return TestgenModels(*build_models(load_generation_settings(), tg), tg)


def run_testgen_job(conn: psycopg.Connection, job: Job, worker_id: str, deps: Deps) -> str:
    started = time.monotonic()
    s = deps.settings
    try:
        if deps.testgen is None:
            raise TestgenError("This worker is not configured for test-set generation.")
        params = TestsetParams.from_payload(job.payload, job.workspace_id)
        rt = Runtime(
            conn=conn, params=params, job_id=job.id, worker_id=worker_id, generator=deps.testgen.generator, critic=deps.testgen.critic,
            embedder=deps.embedder, store=deps.store, settings=deps.testgen.settings, checkpoint=deps.checkpoint,
        )
        summary = TestsetGenerator(rt).run()
        note = summary.text(params.target)
        with tenant_tx(conn, params.workspace_id):
            if not finish_job(conn, job, worker_id, "succeeded", note):
                raise OwnershipLost
        log.info("testgen job finished " + kv(job=job.id, seconds=round(time.monotonic() - started, 1), summary=note))
        return "succeeded"
    except OwnershipLost:
        log.warning("job abandoned: this worker no longer owns it " + kv(job=job.id, worker=worker_id))
        return "abandoned"
    except ShutdownRequested:
        try:
            released = release_job(conn, job, worker_id, "Released because the worker was shutting down.")
        except Exception:
            log.exception("could not release job " + kv(job=job.id))
            released = False
        return "released" if released else "abandoned"
    except IngestionError as exc:  # includes TestgenError, StorageError, EmbeddingError
        message, retryable = str(exc), exc.retryable
    except LLMConfigError:
        message, retryable = "The model configuration is invalid.", False
    except _TRANSIENT:
        log.exception("transient infrastructure error " + kv(job=job.id))
        message, retryable = "A temporary infrastructure or model-provider problem interrupted generation.", True
    except Exception:
        log.exception("unexpected error in generate_testset job " + kv(job=job.id))
        message, retryable = "Internal error while generating the test set (details are in the worker log).", False

    try:
        t = fail_job(conn, job, worker_id, message, retryable=retryable, base=s.retry_base_seconds, cap=s.retry_max_seconds)
    except Exception:
        log.exception("could not record job failure " + kv(job=job.id))
        return "abandoned"
    if t is None:
        return "abandoned"
    if t.will_retry:
        log.warning("job will retry " + kv(job=job.id, attempt=f"{t.attempts}/{t.max_attempts}", reason=message[:200]))
        return "retrying"
    log.error("job ended " + kv(job=job.id, status=t.status, reason=message[:200]))
    return t.status
