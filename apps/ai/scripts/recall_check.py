"""Filtered-recall check: how well does the HNSW index do when a tenant filter is applied, compared with an exact scan?

Mode 1, synthetic (default; needs DATABASE_URL_OWNER and DATABASE_URL_WORKER, creates and removes its own workspaces):
    python scripts/recall_check.py [--big 3000] [--small 30] [--queries 20] [--top-k 10] [--spread 0.15] [--seed 1]
  Builds one big tenant and one small tenant whose vectors lie in the same clusters, so the small tenant is "crowded out" in
  the index, then prints recall@k, the share of queries that came back short, and latency for raw HNSW at several ef_search
  values and for the production 'auto' strategy.

Mode 2, your data (read-only; needs DATABASE_URL_WORKER):
    python scripts/recall_check.py --workspace <uuid> [--config <uuid>] [--queries 30]
  Uses vectors of randomly chosen stored chunks as queries. Real questions are harder than this (a stored vector always has
  itself as a perfect match, which is excluded here by asking for k+1 and dropping it is NOT done: treat the numbers as an
  optimistic sanity check, not a quality benchmark).

Exit code 0 when 'auto' never returns short results and its recall is at least --min-recall (default 0.8; the index builds differently each run, so the big tenant varies by about 0.1), else 1.
Synthetic vectors are isotropic noise around cluster centres; real embeddings behave better, so absolute numbers are pessimistic.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path
from uuid import UUID

AI_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI_DIR / "src"))
sys.path.insert(0, str(AI_DIR / "tests"))

from evalrag_ai.db.tenant import connect, tenant_tx  # noqa: E402
from evalrag_ai.retrieval.recall import RecallPoint, clustered_vectors, make_centers, recall_sweep  # noqa: E402
from helpers.env import get_env  # noqa: E402


def show(title: str, points: list[RecallPoint]) -> None:
    print(f"\n{title}")
    print(f"  {'strategy':<28}{'recall@k':>9}{'short%':>8}{'rows':>7}{'ms/q':>9}   used")
    for p in points:
        print(f"  {p.label:<28}{p.recall:>9.3f}{p.short_rate * 100:>7.0f}%{p.mean_rows:>7.1f}{p.mean_ms:>9.1f}   {p.strategies}")


def synthetic(args, worker) -> list[RecallPoint]:
    from conftest import Seeder  # reuse the test seeding helpers
    from helpers.vectors import seed_vectors

    owner = connect(get_env("DATABASE_URL_OWNER"))
    seeder = Seeder(owner, None)  # type: ignore[arg-type]
    try:
        rng = random.Random(args.seed)
        centers = make_centers(random.Random(args.seed + 1), 30, 768)
        big, small = seeder.tenant(provider="hashing", model="hash-768"), seeder.tenant(provider="hashing", model="hash-768")
        print(f"seeding {args.big} + {args.small} synthetic vectors ...")
        seed_vectors(owner, big.ws, big.user, big.cfg, clustered_vectors(rng, centers, args.big, spread=args.spread))
        small_vecs = clustered_vectors(rng, centers, args.small, spread=args.spread)
        seed_vectors(owner, small.ws, small.user, small.cfg, small_vecs)
        owner.execute("ANALYZE chunk_embeddings")
        # exact_threshold below the small tenant's size, so 'auto' has to use (and verify) the index instead of just scanning
        small_pts = recall_sweep(worker, small.ws, small.cfg, small_vecs[: args.queries], top_k=args.top_k, auto_exact_threshold=args.small // 2)
        show(f"SMALL tenant ({args.small} vectors) inside a table of {args.big + args.small}  (the hard case)", small_pts)
        big_q = clustered_vectors(random.Random(args.seed + 2), centers, args.queries, spread=args.spread)
        big_pts = recall_sweep(worker, big.ws, big.cfg, big_q, top_k=args.top_k, auto_exact_threshold=args.big // 2)
        show(f"BIG tenant ({args.big} vectors)", big_pts)
        return [small_pts[-1], big_pts[-1]]
    finally:
        seeder.cleanup()
        owner.close()


def on_real_data(args, worker) -> list[RecallPoint]:
    ws = args.workspace
    with tenant_tx(worker, ws):
        cfg = args.config or worker.execute("SELECT id FROM index_configs WHERE workspace_id = %s AND is_default", (ws,)).fetchone()["id"]
        rows = worker.execute(
            "SELECT embedding::text AS v FROM chunk_embeddings WHERE workspace_id = %s AND index_config_id = %s ORDER BY random() LIMIT %s", (ws, cfg, args.queries)
        ).fetchall()
    if not rows:
        print("No vectors found for that workspace and recipe.", file=sys.stderr)
        raise SystemExit(2)
    queries = [[float(x) for x in r["v"].strip("[]").split(",")] for r in rows]
    pts = recall_sweep(worker, ws, cfg, queries, top_k=args.top_k, auto_exact_threshold=args.exact_threshold)
    show(f"Your data: workspace {ws}", pts)
    return [pts[-1]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--big", type=int, default=3000)
    ap.add_argument("--small", type=int, default=30)
    ap.add_argument("--queries", type=int, default=20)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--spread", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workspace", type=UUID, default=None)
    ap.add_argument("--config", type=UUID, default=None)
    ap.add_argument("--exact-threshold", type=int, default=10_000, help="real-data mode: the threshold 'auto' uses")
    ap.add_argument("--min-recall", type=float, default=0.8)
    args = ap.parse_args()
    if not get_env("DATABASE_URL_WORKER") or (not args.workspace and not get_env("DATABASE_URL_OWNER")):
        print("Set DATABASE_URL_WORKER (and DATABASE_URL_OWNER for the synthetic mode).", file=sys.stderr)
        return 2
    worker = connect(get_env("DATABASE_URL_WORKER"))
    try:
        auto_points = on_real_data(args, worker) if args.workspace else synthetic(args, worker)
    finally:
        worker.close()
    bad = [p for p in auto_points if p.short_rate > 0 or p.recall < args.min_recall]
    print("\nRESULT:", "OK, 'auto' never returned short results and met the recall target." if not bad else
          f"PROBLEM: 'auto' fell short in {len(bad)} case(s); see the table above.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
