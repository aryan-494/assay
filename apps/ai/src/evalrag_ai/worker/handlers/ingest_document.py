"""Handler for `ingest_document` jobs (blueprint 7.4).

Transaction boundaries (network and CPU work never hold a database transaction open):
  1. short tx   load document + recipe, mark processing
  2. no tx      download, verify SHA-256, parse, normalize, chunk, store the normalized text
  3. short tx   read which chunk hashes are already in embedding_cache
  4. no tx      embed only the missing texts
  5. ONE tx     lock the document row, re-check it is not deleted, upsert chunks, store embeddings, set statuses,
                bump corpus_version and mark the job succeeded. All of it commits together or not at all.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from evalrag_ai.core.config import WorkerSettings
from evalrag_ai.core.logging import kv
from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.ingestion.errors import (
    DocumentGone, EmbeddingError, IngestionError, JobPayloadError, OwnershipLost, RecipeError, ShutdownRequested,
)
from evalrag_ai.ingestion.parsers import ParseLimits
from evalrag_ai.ingestion.pipeline import PARSE_VERSION, Processed, process_document
from evalrag_ai.providers.embeddings import EmbeddingProvider
from evalrag_ai.storage import ObjectStore
from evalrag_ai.worker.lifecycle import fail_job, release_job
from evalrag_ai.worker.queue import Job, finish_job

log = logging.getLogger(__name__)

TOKEN_METHOD = {"token_count_method": "chars/4 estimate"}


def _no_checkpoint() -> None:
    return None


@dataclass(slots=True)
class Deps:
    settings: WorkerSettings
    store: ObjectStore
    embedder: EmbeddingProvider
    # Called between phases. Raises OwnershipLost (the job was taken away) or ShutdownRequested (release it).
    checkpoint: Callable[[], None] = _no_checkpoint
    # Models for `generate_testset` jobs (testgen.handler.TestgenModels). None = this worker does not run those jobs.
    testgen: Any = None


def _vec(v: list[float]) -> str:
    return "[" + ",".join(format(x, ".9g") for x in v) + "]"


def _payload_ids(job: Job) -> tuple[UUID, UUID]:
    if job.workspace_id is None:
        raise JobPayloadError("The job has no workspace.")
    p: dict[str, Any] = job.payload or {}
    try:
        doc_id, cfg_id = UUID(str(p["documentId"])), UUID(str(p["indexConfigId"]))
        if "workspaceId" in p and UUID(str(p["workspaceId"])) != job.workspace_id:
            raise JobPayloadError("The job payload belongs to a different workspace.")
    except (KeyError, ValueError):
        raise JobPayloadError("The job payload is missing a valid documentId or indexConfigId.") from None
    return doc_id, cfg_id


# Errors that are not IngestionErrors but are still worth retrying: the infrastructure, not the document, was the problem.
_TRANSIENT_EXCEPTIONS = (psycopg.OperationalError, psycopg.InterfaceError, TimeoutError, ConnectionError)


def run_ingest_job(conn: psycopg.Connection, job: Job, worker_id: str, deps: Deps) -> str:
    """Process one claimed job. Returns what happened to it:

    'succeeded' | 'canceled' (document deleted) | 'failed' (permanent error) | 'retrying' (requeued with backoff)
    | 'dead' (retries used up) | 'released' (shutdown) | 'abandoned' (this worker lost the job; nothing written)
    """
    started = time.monotonic()
    s = deps.settings
    try:
        chunk_count = _ingest(conn, job, worker_id, deps)
        log.info("job succeeded " + kv(job=job.id, chunks=chunk_count, seconds=round(time.monotonic() - started, 2)))
        return "succeeded"
    except DocumentGone:
        _cancel(conn, job, worker_id)
        log.info("job canceled: document deleted " + kv(job=job.id))
        return "canceled"
    except OwnershipLost:
        log.warning("job abandoned: this worker no longer owns it " + kv(job=job.id, worker=worker_id))
        return "abandoned"
    except ShutdownRequested:
        released = _release(conn, job, worker_id)
        log.info("job released for shutdown " + kv(job=job.id, released=released))
        return "released" if released else "abandoned"
    except IngestionError as exc:
        message, retryable = str(exc), exc.retryable
    except _TRANSIENT_EXCEPTIONS:
        log.exception("transient infrastructure error " + kv(job=job.id))
        message, retryable = "A temporary infrastructure problem interrupted processing.", True
    except Exception:
        log.exception("unexpected error in ingest job " + kv(job=job.id))
        message, retryable = "Internal error while processing the document (details are in the worker log).", False

    transition = _record_failure(conn, job, worker_id, message, retryable, s)
    if transition is None:
        log.warning("failure not recorded: job is no longer owned or the database is unreachable " + kv(job=job.id))
        return "abandoned"
    if transition.will_retry:
        log.warning("job will retry " + kv(job=job.id, attempt=f"{transition.attempts}/{transition.max_attempts}", in_s=round(transition.delay_seconds), reason=message[:200]))
        return "retrying"
    log.error("job ended " + kv(job=job.id, status=transition.status, attempts=transition.attempts, reason=message[:200]))
    return transition.status  # 'failed' or 'dead'


# ---------------------------------------------------------------- pipeline

def _ingest(conn: psycopg.Connection, job: Job, worker_id: str, deps: Deps) -> int:
    doc_id, cfg_id = _payload_ids(job)
    ws = job.workspace_id
    assert ws is not None

    # 1. load and mark processing
    with tenant_tx(conn, ws):
        doc = conn.execute(
            "SELECT id, mime_type, size_bytes, content_sha256, storage_key, deleted_at FROM documents WHERE id = %s", (doc_id,)
        ).fetchone()
        if doc is None:
            raise JobPayloadError("The document does not exist in this workspace.")
        if doc["deleted_at"] is not None:
            raise DocumentGone
        cfg = conn.execute("SELECT * FROM index_configs WHERE id = %s", (cfg_id,)).fetchone()
        if cfg is None:
            raise JobPayloadError("The index recipe does not exist in this workspace.")
        conn.execute("UPDATE documents SET status = 'processing', error = NULL WHERE id = %s AND status IN ('uploaded', 'failed')", (doc_id,))
        conn.execute(
            """INSERT INTO document_index_status (document_id, index_config_id, workspace_id, status)
               VALUES (%s, %s, %s, 'processing')
               ON CONFLICT (document_id, index_config_id) DO UPDATE SET status = 'processing', error = NULL, updated_at = now()""",
            (doc_id, cfg_id, ws),
        )

    deps.checkpoint()
    _check_recipe(cfg, deps)
    sha = bytes(doc["content_sha256"])

    # 2. download, parse, chunk, keep the normalized text
    data = deps.store.get_bytes(doc["storage_key"], expected_size=doc["size_bytes"], expected_sha256=sha)
    s = deps.settings
    processed = process_document(
        data, doc["mime_type"],
        chunk_strategy=cfg["chunk_strategy"], chunk_size=cfg["chunk_size"], chunk_overlap=cfg["chunk_overlap"],
        limits=ParseLimits(s.parse_max_pages, s.parse_timeout_seconds, s.parse_max_chars),
    )
    deps.checkpoint()
    parsed_key = f"parsed/{ws}/{sha.hex()}/{PARSE_VERSION}.txt"
    deps.store.put_bytes(parsed_key, processed.parsed.text.encode("utf-8"), "text/plain; charset=utf-8")

    deps.checkpoint()

    # 3 + 4. embed only what the cache does not have
    model_key = deps.embedder.model_key
    unique = {c.sha256: c.text for c in processed.chunks}
    with tenant_tx(conn, ws):
        rows = conn.execute(
            "SELECT content_sha256 FROM embedding_cache WHERE workspace_id = %s AND model_key = %s AND content_sha256 = ANY(%s)",
            (ws, model_key, list(unique)),
        ).fetchall()
    cached = {bytes(r["content_sha256"]) for r in rows}
    missing = [(h, t) for h, t in unique.items() if h not in cached]
    vectors = deps.embedder.embed_documents([t for _, t in missing]) if missing else []
    new_embeddings = [(h, v) for (h, _), v in zip(missing, vectors, strict=True)]
    log.info("embedding " + kv(job=job.id, chunks=len(processed.chunks), unique=len(unique), cached=len(cached), embedded=len(missing)))

    # 5. persist atomically
    deps.checkpoint()  # last chance to stop before writing
    with tenant_tx(conn, ws):
        _persist(conn, ws, doc_id, cfg_id, processed, parsed_key, model_key, new_embeddings)
        if not finish_job(conn, job, worker_id, "succeeded"):
            raise OwnershipLost  # rolls the whole transaction back: nothing is written
    return len(processed.chunks)


def _check_recipe(cfg: dict[str, Any], deps: Deps) -> None:
    """Never write vectors that the recipe (or the vector column) does not expect."""
    e = deps.embedder
    if (cfg["embedding_provider"], cfg["embedding_model"]) != (deps.settings.embedding_provider, deps.settings.embedding_model):
        raise RecipeError(
            f"The index recipe expects embeddings from {cfg['embedding_provider']}/{cfg['embedding_model']}, "
            f"but this worker is configured for {deps.settings.embedding_provider}/{deps.settings.embedding_model}."
        )
    if cfg["embedding_dim"] != e.dimensions:
        raise RecipeError(f"The index recipe needs {cfg['embedding_dim']}-dimension embeddings; the worker produces {e.dimensions}.")


def _persist(
    conn: psycopg.Connection, ws: UUID, doc_id: UUID, cfg_id: UUID, processed: Processed, parsed_key: str,
    model_key: str, new_embeddings: list[tuple[bytes, list[float]]],
) -> None:
    locked = conn.execute("SELECT deleted_at FROM documents WHERE id = %s FOR UPDATE", (doc_id,)).fetchone()
    if locked is None or locked["deleted_at"] is not None:
        raise DocumentGone  # raised inside the tx: nothing below is written

    chunks = processed.chunks
    n = len(chunks)
    existing = {
        r["ordinal"]: (r["id"], bytes(r["content_sha256"]))
        for r in conn.execute(
            "SELECT id, ordinal, content_sha256 FROM chunks WHERE document_id = %s AND index_config_id = %s", (doc_id, cfg_id)
        ).fetchall()
    }
    conn.execute("DELETE FROM chunks WHERE document_id = %s AND index_config_id = %s AND ordinal >= %s", (doc_id, cfg_id, n))
    with conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO chunks (workspace_id, document_id, index_config_id, ordinal, content, content_sha256,
                                   token_count, char_start, char_end, page_start, page_end, metadata)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (document_id, index_config_id, ordinal) DO UPDATE SET
                 content = EXCLUDED.content, content_sha256 = EXCLUDED.content_sha256, token_count = EXCLUDED.token_count,
                 char_start = EXCLUDED.char_start, char_end = EXCLUDED.char_end,
                 page_start = EXCLUDED.page_start, page_end = EXCLUDED.page_end, metadata = EXCLUDED.metadata
               WHERE (chunks.content_sha256, chunks.char_start, chunks.char_end, chunks.page_start, chunks.page_end, chunks.token_count)
                     IS DISTINCT FROM (EXCLUDED.content_sha256, EXCLUDED.char_start, EXCLUDED.char_end, EXCLUDED.page_start, EXCLUDED.page_end, EXCLUDED.token_count)""",
            [
                (ws, doc_id, cfg_id, c.ordinal, c.text, c.sha256, c.token_count, c.start, c.end, c.page_start, c.page_end, Jsonb(TOKEN_METHOD))
                for c in chunks
            ],
        )
    stale = [cid for ordinal, (cid, old_sha) in existing.items() if ordinal < n and old_sha != chunks[ordinal].sha256]
    if stale:  # the chunk id is kept but its text changed: its old vector is wrong
        conn.execute("DELETE FROM chunk_embeddings WHERE chunk_id = ANY(%s)", (stale,))

    if new_embeddings:
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO embedding_cache (workspace_id, model_key, content_sha256, embedding) VALUES (%s, %s, %s, %s::vector) ON CONFLICT DO NOTHING",
                [(ws, model_key, h, _vec(v)) for h, v in new_embeddings],
            )
    conn.execute(
        """INSERT INTO chunk_embeddings (chunk_id, workspace_id, index_config_id, embedding)
           SELECT c.id, c.workspace_id, c.index_config_id, ec.embedding
           FROM chunks c JOIN embedding_cache ec
             ON ec.workspace_id = c.workspace_id AND ec.model_key = %s AND ec.content_sha256 = c.content_sha256
           WHERE c.document_id = %s AND c.index_config_id = %s
           ON CONFLICT (chunk_id) DO NOTHING""",
        (model_key, doc_id, cfg_id),
    )
    embedded = conn.execute(
        """SELECT count(*) AS n FROM chunk_embeddings e JOIN chunks c ON c.id = e.chunk_id
           WHERE c.document_id = %s AND c.index_config_id = %s""",
        (doc_id, cfg_id),
    ).fetchone()["n"]
    if embedded != n:
        raise EmbeddingError(f"Embedding integrity check failed: {embedded} vectors for {n} chunks.")

    conn.execute(
        "UPDATE document_index_status SET status = 'ready', chunk_count = %s, error = NULL, updated_at = now() WHERE document_id = %s AND index_config_id = %s",
        (n, doc_id, cfg_id),
    )
    conn.execute(
        """UPDATE documents SET parsed_text_key = %s, parse_version = %s, page_count = %s, error = NULL,
             status = CASE WHEN EXISTS (SELECT 1 FROM document_index_status s WHERE s.document_id = documents.id AND s.status <> 'ready')
                           THEN status ELSE 'ready' END
           WHERE id = %s""",
        (parsed_key, PARSE_VERSION, processed.parsed.page_count, doc_id),
    )
    conn.execute("UPDATE workspaces SET corpus_version = corpus_version + 1 WHERE id = %s", (ws,))


# ---------------------------------------------------------------- terminal states other than success

def _record_failure(conn: psycopg.Connection, job: Job, worker_id: str, message: str, retryable: bool, s: WorkerSettings):
    """Schedule a retry or end the job. None when the job is not ours any more or the database cannot be reached."""
    try:
        return fail_job(conn, job, worker_id, message, retryable=retryable, base=s.retry_base_seconds, cap=s.retry_max_seconds)
    except Exception:
        log.exception("could not record job failure " + kv(job=job.id))
        return None  # the job stays 'running'; without heartbeats the reaper will recover it


def _release(conn: psycopg.Connection, job: Job, worker_id: str) -> bool:
    try:
        return release_job(conn, job, worker_id, "Released because the worker was shutting down.")
    except Exception:
        log.exception("could not release job " + kv(job=job.id))
        return False


def _cancel(conn: psycopg.Connection, job: Job, worker_id: str) -> None:
    try:
        with conn.transaction():
            finish_job(conn, job, worker_id, "canceled", "The document was deleted before processing finished.")
    except Exception:
        log.exception("could not cancel job " + kv(job=job.id))
