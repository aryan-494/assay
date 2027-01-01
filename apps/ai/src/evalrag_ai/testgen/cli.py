"""Operator CLI:  python -m evalrag_ai.testgen.cli {enqueue|status|dedup-report} ...

Uses the worker database role (DATABASE_URL_WORKER). It never prints secrets, prompts or model output.
"""
from __future__ import annotations

import argparse
import json
import sys
from uuid import UUID

from evalrag_ai.core.config import SettingsError, load_settings
from evalrag_ai.db.tenant import connect, tenant_tx
from evalrag_ai.providers.embeddings import build_embedding_provider
from evalrag_ai.testgen.dedup import QuestionIndex, cosine
from evalrag_ai.testgen.enqueue import enqueue_generate_testset
from evalrag_ai.testgen.errors import TestgenError


def _dataset(conn, ws: UUID, name: str) -> dict:
    with tenant_tx(conn, ws):
        row = conn.execute("SELECT id, kind, frozen_at FROM eval_datasets WHERE name = %s", (name,)).fetchone()
    if row is None:
        raise SystemExit("No such dataset in this workspace.")
    return row


def cmd_enqueue(conn, a) -> int:
    params = json.loads(a.params_json) if a.params_json else {}
    params["indexConfigId"] = a.index_config
    if a.target is not None:
        params["target"] = a.target
    r = enqueue_generate_testset(conn, UUID(a.workspace), UUID(a.user), a.name, params)
    print(json.dumps({"jobId": str(r.job_id), "datasetId": str(r.dataset_id), "createdJob": r.created_job, "createdDataset": r.created_dataset}))
    return 0


def cmd_status(conn, a) -> int:
    ws = UUID(a.workspace)
    ds = _dataset(conn, ws, a.name)
    with tenant_tx(conn, ws):
        by = conn.execute("SELECT case_type, review_status, count(*) AS n FROM eval_cases WHERE dataset_id = %s GROUP BY 1, 2 ORDER BY 1, 2", (ds["id"],)).fetchall()
        rej = conn.execute("SELECT reason, count(*) AS n FROM testgen_attempts WHERE dataset_id = %s AND outcome = 'rejected' GROUP BY 1 ORDER BY 2 DESC", (ds["id"],)).fetchall()
        jobs = conn.execute("SELECT id, status, attempts, last_error FROM jobs WHERE dedupe_key = %s OR payload ->> 'datasetId' = %s ORDER BY created_at DESC LIMIT 5", (f"generate_testset:{ds['id']}", str(ds["id"]))).fetchall()
        calls = conn.execute(
            "SELECT purpose, count(*) AS n, sum(input_tokens) AS i, sum(output_tokens) AS o FROM llm_calls WHERE job_id IN (SELECT id FROM jobs WHERE payload ->> 'datasetId' = %s) GROUP BY 1",
            (str(ds["id"]),),
        ).fetchall()
    out = {
        "dataset": {"id": str(ds["id"]), "kind": ds["kind"], "frozen": ds["frozen_at"] is not None},
        "cases": [dict(r) for r in by], "rejections": {r["reason"]: r["n"] for r in rej},
        "jobs": [{"id": str(j["id"]), "status": j["status"], "attempts": j["attempts"], "note": (j["last_error"] or "")[:300]} for j in jobs],
        "modelCalls": [{k: (int(v) if k != "purpose" else v) for k, v in dict(c).items()} for c in calls],
    }
    print(json.dumps(out, indent=2, default=str))
    return 0


def cmd_dedup_report(conn, a) -> int:
    """Nearest-neighbour cosine similarity of every accepted question: the data needed to choose `dedup.semanticThreshold`."""
    ws = UUID(a.workspace)
    ds = _dataset(conn, ws, a.name)
    settings = load_settings()
    embedder = build_embedding_provider(settings)
    with tenant_tx(conn, ws):
        qs = [r["question"] for r in conn.execute("SELECT question FROM eval_cases WHERE dataset_id = %s ORDER BY created_at LIMIT 1000", (ds["id"],)).fetchall()]
    idx = QuestionIndex(embedder, 0.99)
    vecs = [idx.embed(conn, ws, q) for q in qs]
    pairs = []
    for i in range(len(qs)):
        best = max(((cosine(vecs[i], vecs[j]), j) for j in range(len(qs)) if j != i), default=(0.0, -1))
        pairs.append((best[0], i, best[1]))
    pairs.sort(reverse=True)
    buckets = {f"{lo:.2f}-{lo + 0.05:.2f}": 0 for lo in [x / 100 for x in range(0, 100, 5)]}
    for s, _, _ in pairs:
        buckets[f"{int(s * 20) / 20:.2f}-{int(s * 20) / 20 + 0.05:.2f}"] = buckets.get(f"{int(s * 20) / 20:.2f}-{int(s * 20) / 20 + 0.05:.2f}", 0) + 1
    print(json.dumps({"embeddingModel": embedder.model_key, "questions": len(qs), "nearestNeighbourHistogram": {k: v for k, v in buckets.items() if v}}, indent=2))
    print("Most similar pairs (review these by eye to pick a threshold; text shown because it is your own data):")
    for s, i, j in pairs[: a.top]:
        if j >= 0:
            print(f"  {s:.3f}\n    A: {qs[i]}\n    B: {qs[j]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="evalrag_ai.testgen.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("enqueue", "status", "dedup-report"):
        p = sub.add_parser(name)
        p.add_argument("--workspace", required=True)
        p.add_argument("--name", required=True, help="synthetic dataset name (created on first enqueue)")
        if name == "enqueue":
            p.add_argument("--user", required=True)
            p.add_argument("--index-config", required=True)
            p.add_argument("--target", type=int)
            p.add_argument("--params-json", help="extra parameters as JSON, see docs/DAY14.md")
        if name == "dedup-report":
            p.add_argument("--top", type=int, default=15)
    a = ap.parse_args(argv)
    try:
        settings = load_settings()
        conn = connect(settings.database_url_worker.get_secret_value())
    except SettingsError as exc:
        print(exc, file=sys.stderr)
        return 1
    try:
        return {"enqueue": cmd_enqueue, "status": cmd_status, "dedup-report": cmd_dedup_report}[a.cmd](conn, a)
    except (TestgenError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
