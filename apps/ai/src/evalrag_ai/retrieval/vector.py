"""Tenant-scoped vector search over `chunk_embeddings` (cosine distance, pgvector).

Why this is more than one SELECT
--------------------------------
An HNSW index finds the nearest vectors in the WHOLE table and only then applies the `workspace_id` / `index_config_id` filter.
With many tenants, a small tenant can therefore get fewer than `top_k` rows back, or worse neighbours than an exact search
would give. Three defences, in order:

1. Small scope  -> exact scan. If the workspace+recipe has at most `exact_threshold` vectors, scan them all. It is perfect
   and fast at that size, and does not depend on the planner or on index parameters.
2. Large scope  -> HNSW with a high enough `ef_search`, over-fetching a few extra candidates (documents that were deleted
   are removed afterwards, and must not eat into top_k). pgvector 0.8+ iterative scans are switched on when available.
3. Verification -> if fewer than `top_k` rows came back, raise `ef_search` step by step; if that still falls short, fall back
   to an exact scan under a time limit. A result is never silently short while enough data exists.

Every statement runs in a tenant transaction (`set_config('app.workspace_id', ..., true)`), so row-level security applies on
top of the explicit filters here. Soft-deleted documents are never returned.
"""
from __future__ import annotations

import math
import re
import time
from collections.abc import Sequence
from typing import Literal
from uuid import UUID

import psycopg
from psycopg import errors as pg_errors

from evalrag_ai.core.config import EMBEDDING_DIM
from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.retrieval.errors import InvalidQuery, SearchTimeout
from evalrag_ai.retrieval.types import SearchResult, SearchStats, VectorHit

Strategy = Literal["auto", "exact", "ann"]

MAX_TOP_K = 200
HNSW_EF_LIMIT = 1000  # pgvector refuses hnsw.ef_search above this

# ANN path, step 1: only chunk_embeddings is touched, so the HNSW index is usable and the planner has nothing to get wrong.
_NEAREST = """
SELECT ce.chunk_id, ce.embedding <=> %(q)s::vector AS distance
FROM chunk_embeddings ce
WHERE ce.workspace_id = %(ws)s AND ce.index_config_id = %(cfg)s
ORDER BY {order}
LIMIT %(fetch)s
"""
# ANN path, step 2: load the candidates by primary key (a stable plan whatever the table statistics say) and drop deleted documents.
_LOAD = """
SELECT c.id AS chunk_id, c.document_id, d.filename, c.ordinal, c.content, c.char_start, c.char_end, c.page_start, c.page_end
FROM chunks c
JOIN documents d ON d.id = c.document_id
WHERE c.id = ANY(%(ids)s::uuid[]) AND d.deleted_at IS NULL
"""
_ORDER_INDEX = "ce.embedding <=> %(q)s::vector"

# Exact scan: deleted documents are filtered inside, so exactly `top_k` rows come back and no over-fetching is needed.
# `+ 0` makes the ORDER BY expression differ from the index's operator expression, so HNSW cannot be used.
_EXACT = """
SELECT ce.chunk_id, ce.embedding <=> %(q)s::vector AS distance, c.document_id, d.filename, c.ordinal, c.content,
       c.char_start, c.char_end, c.page_start, c.page_end
FROM chunk_embeddings ce
JOIN chunks c    ON c.id = ce.chunk_id
JOIN documents d ON d.id = c.document_id
WHERE ce.workspace_id = %(ws)s AND ce.index_config_id = %(cfg)s AND d.deleted_at IS NULL
ORDER BY (ce.embedding <=> %(q)s::vector) + 0, c.id
LIMIT %(limit)s
"""

_COUNT = "SELECT count(*) AS n FROM (SELECT 1 FROM chunk_embeddings WHERE workspace_id = %(ws)s AND index_config_id = %(cfg)s LIMIT %(cap)s) s"


def vector_literal(vec: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"


def validate_query_vector(vec: Sequence[float]) -> None:
    if len(vec) != EMBEDDING_DIM:
        raise InvalidQuery(f"The query vector has {len(vec)} dimensions; the index uses {EMBEDDING_DIM}.")
    if not all(math.isfinite(x) for x in vec):
        raise InvalidQuery("The query vector contains a non-finite value.")
    if not any(vec):
        raise InvalidQuery("The query vector is all zeros, so it has no direction to compare.")


def pgvector_version(conn: psycopg.Connection) -> str:
    row = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
    return row["extversion"] if row else "unknown"


def _version_tuple(v: str) -> tuple[int, ...]:
    out: list[int] = []
    for part in v.split("."):
        m = re.match(r"\d+", part)  # '4-rc1' -> 4
        out.append(int(m.group()) if m else 0)
    return tuple(out)


def supports_iterative_scan(version: str) -> bool:
    return _version_tuple(version) >= (0, 8, 0)


def _hits(rows: list[dict]) -> list[VectorHit]:
    return [
        VectorHit(
            rank=i, chunk_id=r["chunk_id"], document_id=r["document_id"], filename=r["filename"], ordinal=r["ordinal"], content=r["content"],
            char_start=r["char_start"], char_end=r["char_end"], page_start=r["page_start"], page_end=r["page_end"], distance=float(r["distance"]),
        )
        for i, r in enumerate(rows, start=1)
    ]


def _run(conn, workspace_id, cfg, q, *, limit, fetch, exact, ef, force_index, iterative, timeout_ms) -> list[VectorHit]:
    """One search in its own tenant transaction. All planner/index settings are transaction-local."""
    try:
        with tenant_tx(conn, workspace_id):
            # JIT compilation costs ~100 ms and never pays off for a query that should take a few milliseconds.
            conn.execute("SELECT set_config('statement_timeout', %s, true), set_config('jit', 'off', true)", (str(int(timeout_ms)),))
            if exact:
                rows = conn.execute(_EXACT, {"q": q, "ws": workspace_id, "cfg": cfg, "limit": limit}).fetchall()
                return _hits(rows)
            conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(int(ef)),))
            if iterative:
                conn.execute("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)")
            if force_index:  # diagnostic only: make the planner prefer the HNSW index over btree+sort or a scan
                conn.execute("SELECT set_config('enable_sort', 'off', true), set_config('enable_seqscan', 'off', true), "
                             "set_config('enable_bitmapscan', 'off', true)")
            near = conn.execute(_NEAREST.format(order=_ORDER_INDEX), {"q": q, "ws": workspace_id, "cfg": cfg, "fetch": fetch}).fetchall()
            if not near:
                return []
            if force_index:  # the planner switches must not leak into the load step
                conn.execute("SELECT set_config('enable_sort', 'on', true), set_config('enable_seqscan', 'on', true), set_config('enable_bitmapscan', 'on', true)")
            dist = {r["chunk_id"]: float(r["distance"]) for r in near}
            loaded = conn.execute(_LOAD, {"ids": list(dist)}).fetchall()
    except pg_errors.QueryCanceled:
        raise SearchTimeout(f"The search took longer than {timeout_ms} ms and was cancelled.") from None
    rows = sorted(({**r, "distance": dist[r["chunk_id"]]} for r in loaded), key=lambda r: (r["distance"], str(r["chunk_id"])))[:limit]
    return _hits(rows)


def vector_search(
    conn: psycopg.Connection,
    *,
    workspace_id: UUID,
    index_config_id: UUID,
    query_vector: Sequence[float],
    top_k: int = 5,
    strategy: Strategy = "auto",
    exact_threshold: int = 10_000,
    ef_search: int = 200,
    ef_max: int = HNSW_EF_LIMIT,
    overfetch: int = 3,
    timeout_ms: int = 5_000,
) -> SearchResult:
    """Return the `top_k` chunks closest (cosine) to `query_vector` inside one workspace and one index recipe.

    strategy: 'auto' (recommended), 'exact' (always a full scan of the scope), or 'ann' (diagnostic: HNSW only, one try, no
    verification or fallback; used by the recall check to show what the raw index does).
    """
    if not 1 <= top_k <= MAX_TOP_K:
        raise InvalidQuery(f"top_k must be between 1 and {MAX_TOP_K}.")
    if strategy not in ("auto", "exact", "ann"):
        raise InvalidQuery(f"Unknown strategy {strategy!r}.")
    if not 1 <= ef_search <= HNSW_EF_LIMIT or not 1 <= ef_max <= HNSW_EF_LIMIT or overfetch < 1 or exact_threshold < 0:
        raise InvalidQuery("ef_search, ef_max, overfetch or exact_threshold is out of range.")
    validate_query_vector(query_vector)
    started = time.perf_counter()
    q = vector_literal(query_vector)
    version = pgvector_version(conn)
    iterative = supports_iterative_scan(version)
    fetch0 = min(top_k * overfetch, ef_max)
    common = dict(limit=top_k, iterative=iterative, timeout_ms=timeout_ms)

    def finish(hits, *, strat, reason, in_scope, ef, attempts) -> SearchResult:
        stats = SearchStats(strat, reason, in_scope, ef, attempts, round((time.perf_counter() - started) * 1000, 2), version)
        return SearchResult(hits, stats)

    if strategy == "exact":
        hits = _run(conn, workspace_id, index_config_id, q, fetch=top_k, exact=True, ef=0, force_index=False, **common)
        return finish(hits, strat="exact", reason="forced", in_scope=None, ef=None, attempts=0)

    if strategy == "ann":
        ef = min(max(ef_search, fetch0), ef_max)
        hits = _run(conn, workspace_id, index_config_id, q, fetch=fetch0, exact=False, ef=ef, force_index=True, **common)
        return finish(hits, strat="ann", reason="forced", in_scope=None, ef=ef, attempts=1)

    # auto, step 1: is the scope small enough to scan exactly?
    with tenant_tx(conn, workspace_id):
        in_scope = conn.execute(_COUNT, {"ws": workspace_id, "cfg": index_config_id, "cap": exact_threshold + 1}).fetchone()["n"]
    if in_scope <= exact_threshold:
        # fetch everything in scope that could matter; deleted documents are removed by the outer query
        hits = _run(conn, workspace_id, index_config_id, q, fetch=top_k, exact=True, ef=0, force_index=False, **common)
        return finish(hits, strat="exact", reason="small-set", in_scope=in_scope, ef=None, attempts=0)

    # auto, step 2 and 3: HNSW, verify, escalate, fall back
    ef, fetch, attempts = min(max(ef_search, fetch0), ef_max), fetch0, 0
    while True:
        attempts += 1
        hits = _run(conn, workspace_id, index_config_id, q, fetch=fetch, exact=False, ef=ef, force_index=False, **common)
        if len(hits) >= top_k:
            return finish(hits, strat="ann", reason="index", in_scope=None, ef=ef, attempts=attempts)
        if ef >= ef_max:
            break
        ef = min(ef * 2, ef_max)
        fetch = min(max(fetch, top_k * overfetch) * 2, ef)
    hits = _run(conn, workspace_id, index_config_id, q, fetch=top_k, exact=True, ef=0, force_index=False, **common)
    return finish(hits, strat="ann+exact-fallback", reason="index-short-results", in_scope=None, ef=ef, attempts=attempts)
