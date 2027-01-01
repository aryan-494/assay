"""All database and object-storage access for generation. Every statement runs inside a short tenant transaction;
no transaction is ever open across a model, embedding or object-storage call."""
from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.ingestion.errors import OwnershipLost
from evalrag_ai.providers.embeddings import make_model_key
from evalrag_ai.storage import ObjectStore
from evalrag_ai.testgen.errors import DatasetUnavailable, TestgenPayloadError
from evalrag_ai.testgen.grounding import PassageRef, Span
from evalrag_ai.testgen.sampling import ChunkRow

MAX_CHUNK_ROWS = 200_000
MAX_PARSED_BYTES = 40_000_000
DOC_CACHE_SIZE = 6


@dataclass(frozen=True, slots=True)
class Dataset:
    id: UUID
    kind: str
    frozen_at: datetime | None
    created_by: UUID


@dataclass(frozen=True, slots=True)
class DocInfo:
    id: UUID
    filename: str
    parsed_text_key: str
    parse_version: str
    content_sha256: bytes


@dataclass(slots=True)
class Existing:
    by_type: dict[str, int]
    by_doc: dict[str, int]
    decided: set[str]
    questions: list[str]
    rejected: dict[str, int]


class DocTexts:
    """Parsed document text, fetched on demand, with a small LRU so memory stays bounded."""

    def __init__(self, store: ObjectStore) -> None:
        self._store = store
        self._cache: OrderedDict[UUID, str] = OrderedDict()

    def get(self, doc: DocInfo) -> str:
        if doc.id in self._cache:
            self._cache.move_to_end(doc.id)
            return self._cache[doc.id]
        text = self._store.get_bytes_bounded(doc.parsed_text_key, max_bytes=MAX_PARSED_BYTES).decode("utf-8")
        self._cache[doc.id] = text
        while len(self._cache) > DOC_CACHE_SIZE:
            self._cache.popitem(last=False)
        return text


def load_dataset(conn: psycopg.Connection, ws: UUID, dataset_id: UUID) -> Dataset:
    with tenant_tx(conn, ws):
        r = conn.execute("SELECT id, kind, frozen_at, created_by FROM eval_datasets WHERE id = %s", (dataset_id,)).fetchone()
    return _dataset_or_raise(r)


def _dataset_or_raise(r: dict | None) -> Dataset:
    if r is None:
        raise DatasetUnavailable("The dataset does not exist in this workspace.")
    if r["kind"] != "synthetic":
        raise DatasetUnavailable("Test sets can only be generated into a synthetic dataset.")
    if r["frozen_at"] is not None:
        raise DatasetUnavailable("The dataset is frozen.")
    return Dataset(r["id"], r["kind"], r["frozen_at"], r["created_by"])


def check_recipe(conn: psycopg.Connection, ws: UUID, cfg_id: UUID, embedder_key: str) -> None:
    with tenant_tx(conn, ws):
        r = conn.execute("SELECT embedding_provider, embedding_model, embedding_dim FROM index_configs WHERE id = %s", (cfg_id,)).fetchone()
    if r is None:
        raise TestgenPayloadError("The index recipe does not exist in this workspace.")
    if make_model_key(r["embedding_provider"], r["embedding_model"], r["embedding_dim"]) != embedder_key:
        raise TestgenPayloadError("The index recipe was built with a different embedding model than this worker uses.")


def corpus_version(conn: psycopg.Connection, ws: UUID) -> int:
    with tenant_tx(conn, ws):
        return conn.execute("SELECT corpus_version FROM workspaces WHERE id = %s", (ws,)).fetchone()["corpus_version"]


def existing_state(conn: psycopg.Connection, ws: UUID, dataset_id: UUID) -> Existing:
    with tenant_tx(conn, ws):
        types = conn.execute("SELECT case_type, count(*) AS n FROM eval_cases WHERE dataset_id = %s GROUP BY case_type", (dataset_id,)).fetchall()
        docs = conn.execute(
            "SELECT generation ->> 'anchorDocumentId' AS d, count(*) AS n FROM eval_cases WHERE dataset_id = %s AND generation ? 'anchorDocumentId' GROUP BY 1",
            (dataset_id,),
        ).fetchall()
        attempts = conn.execute("SELECT candidate_key, outcome, reason FROM testgen_attempts WHERE dataset_id = %s", (dataset_id,)).fetchall()
        qs = conn.execute("SELECT question FROM eval_cases WHERE dataset_id = %s", (dataset_id,)).fetchall()
    rejected: dict[str, int] = {}
    for a in attempts:
        if a["outcome"] == "rejected":
            rejected[a["reason"]] = rejected.get(a["reason"], 0) + 1
    return Existing(
        {r["case_type"]: r["n"] for r in types}, {r["d"]: r["n"] for r in docs}, {a["candidate_key"] for a in attempts},
        [r["question"] for r in qs], rejected,
    )


def documents_for_recipe(conn: psycopg.Connection, ws: UUID, cfg_id: UUID) -> dict[UUID, DocInfo]:
    with tenant_tx(conn, ws):
        rows = conn.execute(
            """SELECT d.id, d.filename, d.parsed_text_key, d.parse_version, d.content_sha256
               FROM documents d JOIN document_index_status s ON s.document_id = d.id AND s.index_config_id = %s AND s.status = 'ready'
               WHERE d.deleted_at IS NULL AND d.status = 'ready' AND d.parsed_text_key IS NOT NULL AND d.parse_version IS NOT NULL""",
            (cfg_id,),
        ).fetchall()
    return {r["id"]: DocInfo(r["id"], r["filename"], r["parsed_text_key"], r["parse_version"], bytes(r["content_sha256"])) for r in rows}


def eligible_chunks(conn: psycopg.Connection, ws: UUID, cfg_id: UUID, min_chars: int, max_chars: int) -> list[ChunkRow]:
    with tenant_tx(conn, ws):
        rows = conn.execute(
            """SELECT c.id, c.document_id, c.ordinal, length(c.content) AS n
               FROM chunks c
               JOIN documents d ON d.id = c.document_id AND d.deleted_at IS NULL AND d.status = 'ready'
               JOIN chunk_embeddings e ON e.chunk_id = c.id
               WHERE c.index_config_id = %s AND length(c.content) BETWEEN %s AND %s
               ORDER BY c.document_id, c.ordinal LIMIT %s""",
            (cfg_id, min_chars, max_chars, MAX_CHUNK_ROWS),
        ).fetchall()
    return [ChunkRow(r["id"], r["document_id"], r["ordinal"], r["n"]) for r in rows]


def fetch_passages(conn: psycopg.Connection, ws: UUID, cfg_id: UUID, chunk_ids: list[UUID]) -> list[PassageRef] | None:
    """Passages in the order of `chunk_ids`, numbered from 1. None when any chunk is gone (re-indexed or deleted)."""
    with tenant_tx(conn, ws):
        rows = conn.execute(
            """SELECT c.id, c.document_id, c.content, c.char_start, c.char_end FROM chunks c
               JOIN documents d ON d.id = c.document_id AND d.deleted_at IS NULL
               WHERE c.id = ANY(%s) AND c.index_config_id = %s""",
            (chunk_ids, cfg_id),
        ).fetchall()
    by_id = {r["id"]: r for r in rows}
    if any(i not in by_id for i in chunk_ids):
        return None
    return [PassageRef(n, i, by_id[i]["document_id"], by_id[i]["content"], by_id[i]["char_start"], by_id[i]["char_end"]) for n, i in enumerate(chunk_ids, start=1)]


def nearest_chunks(
    conn: psycopg.Connection, ws: UUID, cfg_id: UUID, anchor: ChunkRow, limit: int, min_chars: int, max_chars: int
) -> list[tuple[ChunkRow, float]]:
    """Closest other chunks by embedding, excluding the anchor and its direct neighbours in the same document."""
    with tenant_tx(conn, ws):
        rows = conn.execute(
            """SELECT c.id, c.document_id, c.ordinal, length(c.content) AS n, 1 - (e.embedding <=> a.embedding) AS sim
               FROM chunk_embeddings a
               JOIN chunk_embeddings e ON e.index_config_id = a.index_config_id AND e.chunk_id <> a.chunk_id
               JOIN chunks c ON c.id = e.chunk_id
               JOIN documents d ON d.id = c.document_id AND d.deleted_at IS NULL AND d.status = 'ready'
               WHERE a.chunk_id = %s AND a.index_config_id = %s AND length(c.content) BETWEEN %s AND %s
                 AND NOT (c.document_id = %s AND abs(c.ordinal - %s) <= 1)
               ORDER BY e.embedding <=> a.embedding LIMIT %s""",
            (anchor.chunk_id, cfg_id, min_chars, max_chars, anchor.document_id, anchor.ordinal, limit),
        ).fetchall()
    return [(ChunkRow(r["id"], r["document_id"], r["ordinal"], r["n"]), float(r["sim"])) for r in rows]


def _lock_writable_dataset(conn: psycopg.Connection, dataset_id: UUID, job_id: UUID, worker_id: str) -> None:
    # Both accepted and rejected paths use the same lock order. A freeze or
    # reaper handoff cannot race the actual candidate write.
    ds = conn.execute("SELECT id, kind, frozen_at, created_by FROM eval_datasets WHERE id = %s FOR UPDATE", (dataset_id,)).fetchone()
    _dataset_or_raise(ds)
    if conn.execute("SELECT 1 FROM jobs WHERE id = %s AND status = 'running' AND locked_by = %s FOR UPDATE", (job_id, worker_id)).fetchone() is None:
        raise OwnershipLost  # rolls back: a stale worker writes nothing


def persist_attempt(conn: psycopg.Connection, ws: UUID, dataset_id: UUID, job_id: UUID, key: str, case_type: str, reason: str, *, worker_id: str) -> None:
    with tenant_tx(conn, ws):
        _lock_writable_dataset(conn, dataset_id, job_id, worker_id)
        conn.execute(
            """INSERT INTO testgen_attempts (workspace_id, dataset_id, candidate_key, case_type, outcome, reason, job_id)
               VALUES (%s, %s, %s, %s, 'rejected', %s, %s) ON CONFLICT (dataset_id, candidate_key) DO NOTHING""",
            (ws, dataset_id, key, case_type, reason, job_id),
        )


class CaseNotPersisted(Exception):
    """The candidate was valid but could not be stored (quota filled, source changed, duplicate). `reason` is a fixed category."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def persist_case(
    conn: psycopg.Connection, *, ws: UUID, dataset_id: UUID, job_id: UUID, worker_id: str, case_id: UUID, key: str, case_type: str,
    question: str, answer: str | None, spans: list[Span], docs: dict[UUID, DocInfo], quota: int, doc_cap: int, anchor_doc: UUID,
    generation: dict[str, Any],
) -> None:
    """The ONE transaction that writes a case: case + evidence + attempt together, or nothing.

    Under a lock on the dataset row (serialises concurrent generators) it re-checks everything that could have changed
    during the model calls: the job is still ours, the dataset is still an unfrozen synthetic one, the source documents are
    alive and unchanged, the type quota and per-document cap are not exceeded, and the question is not a duplicate.
    """
    with tenant_tx(conn, ws):
        _lock_writable_dataset(conn, dataset_id, job_id, worker_id)
        ids = sorted({s.document_id for s in spans} | {anchor_doc}, key=str)
        live = conn.execute(
            "SELECT id, parse_version, parsed_text_key, content_sha256 FROM documents WHERE id = ANY(%s) AND deleted_at IS NULL FOR SHARE", (ids,)
        ).fetchall()
        current = {r["id"]: r for r in live}
        for d in ids:
            r = current.get(d)
            if r is None or r["parse_version"] != docs[d].parse_version or r["parsed_text_key"] != docs[d].parsed_text_key or bytes(r["content_sha256"]) != docs[d].content_sha256:
                raise CaseNotPersisted("source_changed")
        n_type = conn.execute("SELECT count(*) AS n FROM eval_cases WHERE dataset_id = %s AND case_type = %s", (dataset_id, case_type)).fetchone()["n"]
        if n_type >= quota:
            raise CaseNotPersisted("quota_filled")
        n_doc = conn.execute("SELECT count(*) AS n FROM eval_cases WHERE dataset_id = %s AND generation ->> 'anchorDocumentId' = %s", (dataset_id, str(anchor_doc))).fetchone()["n"]
        if n_doc >= doc_cap:
            raise CaseNotPersisted("document_cap")
        if conn.execute("SELECT 1 FROM eval_cases WHERE dataset_id = %s AND generation ->> 'questionKey' = %s", (dataset_id, generation["questionKey"])).fetchone():
            raise CaseNotPersisted("duplicate_exact")
        inserted = conn.execute(
            """INSERT INTO eval_cases (id, workspace_id, dataset_id, case_type, question, reference_answer, review_status, generation)
               VALUES (%s, %s, %s, %s, %s, %s, 'pending', %s) ON CONFLICT (id) DO NOTHING RETURNING id""",
            (case_id, ws, dataset_id, case_type, question, answer, Jsonb(generation)),
        ).fetchone()
        if inserted is not None:
            with conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO eval_case_evidence (workspace_id, case_id, document_id, parse_version, char_start, char_end, evidence_text)
                       VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                    [(ws, case_id, s.document_id, docs[s.document_id].parse_version, s.char_start, s.char_end, s.text) for s in spans],
                )
        conn.execute(
            """INSERT INTO testgen_attempts (workspace_id, dataset_id, candidate_key, case_type, outcome, reason, case_id, job_id)
               VALUES (%s, %s, %s, %s, 'accepted', NULL, %s, %s) ON CONFLICT (dataset_id, candidate_key) DO NOTHING""",
            (ws, dataset_id, key, case_type, case_id, job_id),
        )
