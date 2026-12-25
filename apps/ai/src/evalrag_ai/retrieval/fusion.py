"""Reciprocal Rank Fusion: merge several ranked lists into one without comparing their (incomparable) scores.

    score(item) = sum over lists of  weight / (k + rank_in_list)        rank starts at 1, k = 60 by default

An item missing from a list simply contributes nothing for that list. Pure functions, no database.
"""
from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
from typing import Generic, TypeVar

from evalrag_ai.retrieval.errors import InvalidQuery

K = TypeVar("K", bound=Hashable)
RRF_K = 60


@dataclass(frozen=True, slots=True)
class Fused(Generic[K]):
    key: K
    score: float
    ranks: Mapping[str, int] = field(default_factory=dict)  # list name -> 1-based rank, only for lists that contain the item


def validate_rrf_options(
    k: int,
    weights: Mapping[str, float] | None,
    ranking_names: Iterable[str],
) -> dict[str, float]:
    """Validate ranking configuration before retrieval begins."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise InvalidQuery("The RRF constant k must be a positive integer.")
    weights = dict(weights or {})
    if any(not isfinite(w) or w < 0 for w in weights.values()):
        raise InvalidQuery("RRF weights must be finite and non-negative.")
    names = tuple(ranking_names)
    if names and not any(weights.get(name, 1.0) > 0 for name in names):
        raise InvalidQuery("At least one ranking must have a positive weight.")
    return weights


def rrf(rankings: Mapping[str, Sequence[K]], *, k: int = RRF_K, weights: Mapping[str, float] | None = None) -> list[Fused[K]]:
    """Fuse `rankings` (list name -> items best first). Duplicates inside one list count once, preserving first-occurrence order.
    Zero-weight rankings are ignored entirely.

    Order of the result: higher score first; ties go to the item with the best single rank, then to a stable text order, so the
    output never depends on dict or set ordering.
    """
    weights = validate_rrf_options(k, weights, rankings)
    scores: dict[K, float] = {}
    ranks: dict[K, dict[str, int]] = {}
    for name in sorted(rankings):
        w = weights.get(name, 1.0)
        if w == 0:
            continue
        items = rankings[name]
        seen: set[K] = set()
        position = 0
        for item in items:
            if item in seen:
                continue
            seen.add(item)
            position += 1
            scores[item] = scores.get(item, 0.0) + w / (k + position)
            ranks.setdefault(item, {})[name] = position
    fused = [Fused(item, score, ranks[item]) for item, score in scores.items()]
    fused.sort(key=lambda f: (-f.score, min(f.ranks.values()), str(f.key)))
    return fused
