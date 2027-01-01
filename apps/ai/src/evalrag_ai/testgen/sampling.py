"""Stratified, deterministic selection of anchor passages. Pure functions: no database, no model."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True, slots=True)
class ChunkRow:
    chunk_id: UUID
    document_id: UUID
    ordinal: int
    chars: int


def stratified_order(rows: list[ChunkRow], rng: random.Random) -> list[ChunkRow]:
    """Round-robin over documents (in random order), taking a random not-yet-used chunk from each in turn.

    Every document contributes one chunk per round, so no document can dominate the front of the list regardless of
    how many chunks it has. The result is a full ordering; callers take as many as they need.
    """
    by_doc: dict[UUID, list[ChunkRow]] = {}
    for r in sorted(rows, key=lambda r: (str(r.document_id), r.ordinal)):  # canonical order first: the rng, not the input order, decides
        by_doc.setdefault(r.document_id, []).append(r)
    docs = list(by_doc)
    rng.shuffle(docs)
    for d in docs:
        rng.shuffle(by_doc[d])
    out: list[ChunkRow] = []
    depth = 0
    while True:
        layer = [by_doc[d][depth] for d in docs if depth < len(by_doc[d])]
        if not layer:
            return out
        out.extend(layer)
        depth += 1


def document_cap(target: int, documents: int, max_share: float) -> int:
    """Most accepted cases one document may anchor. Never below what is needed to reach `target` at all."""
    if documents < 1:
        return 0
    return max(math.ceil(target * max_share), math.ceil(target / documents), 1)
