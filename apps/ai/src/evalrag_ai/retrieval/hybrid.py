"""One entry point for retrieval: vector, keyword (full-text) or hybrid (both, fused with RRF)."""
from __future__ import annotations

import time
from typing import Literal
from uuid import UUID

import psycopg

from evalrag_ai.providers.embeddings import EmbeddingProvider
from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.retrieval.errors import IndexConfigNotFound, InvalidQuery
from evalrag_ai.retrieval.fts import MAX_QUERY_CHARS, FtsStats, fts_search
from evalrag_ai.retrieval.fusion import RRF_K, rrf, validate_rrf_options
from evalrag_ai.retrieval.retriever import VectorRetriever
from evalrag_ai.retrieval.hybrid_types import HybridResult, HybridStats, RetrievedChunk
from evalrag_ai.retrieval.vector import MAX_TOP_K

Mode = Literal["vector", "fts", "hybrid"]
MODES = ("vector", "fts", "hybrid")


class HybridRetriever:
    """`embedder` may be None if you only ever use mode='fts'. Day 7's `VectorRetriever` is reused unchanged for the vector side."""

    def __init__(
        self, conn: psycopg.Connection, embedder: EmbeddingProvider | None, *, rrf_k: int = RRF_K, vector_weight: float = 1.0, fts_weight: float = 1.0,
        timeout_ms: int = 5_000, fts_relaxed: bool = True, **vector_options,
    ) -> None:
        self._conn, self._rrf_k, self._timeout_ms, self._fts_relaxed = conn, rrf_k, timeout_ms, fts_relaxed
        self._weights = validate_rrf_options(
            rrf_k,
            {"vector": vector_weight, "fts": fts_weight},
            MODES[:2],
        )
        if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or timeout_ms < 1:
            raise InvalidQuery("timeout_ms must be a positive integer.")
        self._vector = VectorRetriever(conn, embedder, timeout_ms=timeout_ms, **vector_options) if embedder is not None else None

    def _resolve_config(self, workspace_id: UUID, index_config_id: UUID | None) -> UUID:
        with tenant_tx(self._conn, workspace_id):
            row = self._conn.execute(
                "SELECT id FROM index_configs WHERE workspace_id = %s AND (id = %s OR (%s::uuid IS NULL AND is_default))", (workspace_id, index_config_id, index_config_id)
            ).fetchone()
        if row is None:
            raise IndexConfigNotFound("That index recipe does not exist in this workspace.")
        return row["id"]

    def retrieve(
        self, workspace_id: UUID, question: str, *, mode: Mode = "hybrid", top_k: int = 5, candidates: int = 50, index_config_id: UUID | None = None,
    ) -> HybridResult:
        if mode not in MODES:
            raise InvalidQuery(f"mode must be one of {', '.join(MODES)}.")
        if not isinstance(question, str):
            raise InvalidQuery("The question must be text.")
        if "\x00" in question:
            raise InvalidQuery("The question contains a NUL character.")
        question = question.strip()
        if not question:
            raise InvalidQuery("The question is empty.")
        if len(question) > MAX_QUERY_CHARS:
            raise InvalidQuery(f"The question is longer than {MAX_QUERY_CHARS} characters.")
        if any(
            isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_TOP_K
            for n in (top_k, candidates)
        ):
            raise InvalidQuery(f"top_k and candidates must be between 1 and {MAX_TOP_K}.")
        if mode != "fts" and self._vector is None:
            raise InvalidQuery(f"mode={mode!r} needs an embedder, but this retriever was created without one.")
        started = time.perf_counter()
        cfg = self._resolve_config(workspace_id, index_config_id)
        n = max(candidates, top_k)  # each ranking must be at least top_k long

        vres = self._vector.retrieve(workspace_id, question, index_config_id=cfg, top_k=n) if mode != "fts" else None
        fhits, fstats = fts_search(self._conn, workspace_id=workspace_id, index_config_id=cfg, query=question, limit=n, relaxed=self._fts_relaxed, timeout_ms=self._timeout_ms) if mode != "vector" else ([], None)
        vhits = vres.hits if vres else []

        by_vec = {h.chunk_id: h for h in vhits}
        by_fts = {h.chunk_id: h for h in fhits}
        if mode == "vector":
            order = [(h.chunk_id, 1.0 - h.distance) for h in vhits]
        elif mode == "fts":
            order = [(h.chunk_id, h.score) for h in fhits]
        else:
            order = [(f.key, f.score) for f in rrf({"vector": [h.chunk_id for h in vhits], "fts": [h.chunk_id for h in fhits]}, k=self._rrf_k, weights=self._weights)]

        out: list[RetrievedChunk] = []
        for position, (cid, score) in enumerate(order[:top_k], start=1):
            v, f = by_vec.get(cid), by_fts.get(cid)
            base = v or f  # both carry the same chunk fields
            out.append(RetrievedChunk(
                rank=position, chunk_id=cid, document_id=base.document_id, filename=base.filename, ordinal=base.ordinal, content=base.content,
                char_start=base.char_start, char_end=base.char_end, page_start=base.page_start, page_end=base.page_end, score=score,
                vector_rank=v.rank if v else None, vector_distance=v.distance if v else None,
                fts_rank=f.rank if f else None, fts_score=f.score if f else None, fts_match=f.match if f else None,
            ))
        stats = HybridStats(
            mode=mode, candidates=n, vector=vres.stats if vres else None, fts=fstats, vector_hits=len(vhits), fts_hits=len(fhits),
            overlap=len(by_vec.keys() & by_fts.keys()), rrf_k=self._rrf_k if mode == "hybrid" else None, elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        return HybridResult(out, stats)
