"""Result types for HybridRetriever (kept apart from types.py so Day 7's module stays untouched)."""
from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from evalrag_ai.retrieval.fts import FtsStats
from evalrag_ai.retrieval.types import SearchStats


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """One result of `HybridRetriever`, whatever the mode. Says where each ranking put it, so a result is explainable."""

    rank: int  # final position, 1 = best
    chunk_id: UUID
    document_id: UUID
    filename: str
    ordinal: int
    content: str
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None
    score: float  # vector mode: cosine similarity; fts mode: normalised ts_rank_cd; hybrid: RRF score. Not comparable across modes.
    vector_rank: int | None = None
    vector_distance: float | None = None
    fts_rank: int | None = None
    fts_score: float | None = None
    fts_match: str | None = None  # 'strict' | 'relaxed'


@dataclass(frozen=True, slots=True)
class HybridStats:
    mode: str
    candidates: int
    vector: SearchStats | None
    fts: FtsStats | None
    vector_hits: int
    fts_hits: int
    overlap: int  # chunks found by both searches
    rrf_k: int | None
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class HybridResult:
    hits: list[RetrievedChunk]
    stats: HybridStats
