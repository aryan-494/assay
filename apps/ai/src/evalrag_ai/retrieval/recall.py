"""Measuring how good the vector index is, compared with an exact scan of the same scope (ground truth).

Recall@k = |approximate top-k  ∩  exact top-k| / k, averaged over queries. `short_rate` is the share of queries that returned
fewer than k rows even though the scope holds more than k vectors, the typical symptom of an HNSW index plus a restrictive
filter. Used by `scripts/recall_check.py` and the tests; it only reads.
"""
from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

import psycopg

from evalrag_ai.retrieval.vector import vector_search


@dataclass(frozen=True, slots=True)
class RecallPoint:
    label: str  # e.g. 'ann ef=40' or 'auto'
    recall: float  # 0..1
    short_rate: float  # 0..1
    mean_rows: float
    mean_ms: float
    strategies: dict[str, int]  # how many queries used each strategy


def recall_point(
    conn: psycopg.Connection, workspace_id: UUID, cfg: UUID, queries: Sequence[Sequence[float]], truth: list[set[UUID]], *,
    top_k: int, label: str, **search_kwargs,
) -> RecallPoint:
    rec, short, rows, ms = 0.0, 0, 0, 0.0
    strategies: dict[str, int] = {}
    for q, want in zip(queries, truth, strict=True):
        res = vector_search(conn, workspace_id=workspace_id, index_config_id=cfg, query_vector=q, top_k=top_k, **search_kwargs)
        got = {h.chunk_id for h in res.hits}
        rec += len(got & want) / max(1, len(want))
        short += len(res.hits) < min(top_k, len(want))
        rows += len(res.hits)
        ms += res.stats.elapsed_ms
        strategies[res.stats.strategy] = strategies.get(res.stats.strategy, 0) + 1
    n = max(1, len(queries))
    return RecallPoint(label, rec / n, short / n, rows / n, ms / n, strategies)


def exact_truth(conn: psycopg.Connection, workspace_id: UUID, cfg: UUID, queries: Sequence[Sequence[float]], top_k: int) -> list[set[UUID]]:
    out = []
    for q in queries:
        res = vector_search(conn, workspace_id=workspace_id, index_config_id=cfg, query_vector=q, top_k=top_k, strategy="exact")
        out.append({h.chunk_id for h in res.hits})
    return out


def recall_sweep(
    conn: psycopg.Connection, workspace_id: UUID, cfg: UUID, queries: Sequence[Sequence[float]], *, top_k: int = 10,
    ef_values: Sequence[int] = (40, 100, 200, 400), auto_exact_threshold: int = 10_000,
) -> list[RecallPoint]:
    """Raw HNSW at several ef_search values (diagnostic), then the production 'auto' strategy."""
    truth = exact_truth(conn, workspace_id, cfg, queries, top_k)
    points = [
        recall_point(conn, workspace_id, cfg, queries, truth, top_k=top_k, label=f"raw hnsw ef_search={ef}", strategy="ann", ef_search=ef)
        for ef in ef_values
    ]
    points.append(recall_point(conn, workspace_id, cfg, queries, truth, top_k=top_k, label="auto (production)", strategy="auto", exact_threshold=auto_exact_threshold))
    return points


# ---- synthetic data (stdlib only), clustered like real embeddings so that nearest-neighbour search is meaningful ----------

def make_centers(rng: random.Random, n_centers: int, dim: int) -> list[list[float]]:
    return [_unit([rng.gauss(0, 1) for _ in range(dim)]) for _ in range(n_centers)]


def clustered_vectors(rng: random.Random, centers: list[list[float]], n: int, *, spread: float = 0.35) -> list[list[float]]:
    """Each vector = a random cluster centre (unit length) + Gaussian noise whose total length is about `spread`."""
    dim = len(centers[0])
    sigma = spread / dim ** 0.5
    return [_unit([x + rng.gauss(0, sigma) for x in centers[rng.randrange(len(centers))]]) for _ in range(n)]


def _unit(v: list[float]) -> list[float]:
    n = sum(x * x for x in v) ** 0.5
    return [x / n for x in v]
