from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True, slots=True)
class VectorHit:
    rank: int  # 1 = closest
    chunk_id: UUID
    document_id: UUID
    filename: str
    ordinal: int
    content: str
    char_start: int  # offsets into the document's normalized text, in Unicode code points
    char_end: int
    page_start: int | None
    page_end: int | None
    distance: float  # cosine distance, 0 = same direction, 2 = opposite

    @property
    def score(self) -> float:
        """Cosine similarity (1 - distance). Only comparable between results from the same embedding model."""
        return 1.0 - self.distance


@dataclass(frozen=True, slots=True)
class SearchStats:
    """How the answer was produced. Stored in traces later; also what the recall check inspects."""

    strategy: str  # 'exact' | 'ann' | 'ann+exact-fallback'
    reason: str  # why that strategy: 'small-set', 'forced', 'index', 'index-short-results'
    candidates_in_scope: int | None  # rows in this workspace+recipe, counted up to the exact threshold (None = more than that)
    ef_search: int | None
    attempts: int  # ANN attempts made (1 = no escalation needed)
    elapsed_ms: float
    pgvector_version: str


@dataclass(frozen=True, slots=True)
class SearchResult:
    hits: list[VectorHit]
    stats: SearchStats
