"""OPT-IN live acceptance for test-set generation. Spends real Gemini calls. NOT run by pytest, never by CI.

  ASSAY_LIVE_GEMINI=1 TESTGEN_ENABLED=true python tests/manual/testgen_live.py \
      --workspace <uuid> --user <uuid> --index-config <uuid> [--target 6] [--name live-acceptance]

Needs the usual worker environment (DATABASE_URL_WORKER, S3_*, EMBEDDING_*, GEMINI_API_KEY, LLM_MODEL; optionally
TESTGEN_MODEL, TESTGEN_CRITIC_MODEL). It enqueues a SMALL job with a hard model-call cap, runs one worker pass over it
and prints what happened, so a human can judge the cases. The cases stay `pending`: nothing here approves anything.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from uuid import UUID

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from evalrag_ai.core.config import load_settings  # noqa: E402
from evalrag_ai.db.tenant import connect, tenant_tx  # noqa: E402
from evalrag_ai.providers.embeddings import build_embedding_provider  # noqa: E402
from evalrag_ai.storage import ObjectStore, S3Settings  # noqa: E402
from evalrag_ai.testgen.enqueue import enqueue_generate_testset  # noqa: E402
from evalrag_ai.testgen.handler import load_testgen_models  # noqa: E402
from evalrag_ai.worker.handlers.ingest_document import Deps  # noqa: E402
from evalrag_ai.worker.main import run_worker  # noqa: E402


def main() -> int:
    if os.environ.get("ASSAY_LIVE_GEMINI") != "1":
        print("Refusing to run: set ASSAY_LIVE_GEMINI=1 to confirm you want to spend real model calls.", file=sys.stderr)
        return 2
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--user", required=True)
    ap.add_argument("--index-config", required=True)
    ap.add_argument("--target", type=int, default=6)
    ap.add_argument("--name", default="live-acceptance")
    a = ap.parse_args()
    models = load_testgen_models()
    if models is None:
        print("TESTGEN_ENABLED is not true.", file=sys.stderr)
        return 2
    settings = load_settings()
    ws = UUID(a.workspace)
    conn = connect(settings.database_url_worker.get_secret_value())
    cap = min(400, max(30, a.target * 10))
    enq = enqueue_generate_testset(conn, ws, UUID(a.user), a.name, {"indexConfigId": a.index_config, "target": a.target, "maxLlmCalls": cap, "maxRuntimeSeconds": 1800})
    print(f"job {enq.job_id} dataset {enq.dataset_id} (call cap {cap})")
    deps = Deps(settings, ObjectStore(S3Settings.from_worker(settings)), build_embedding_provider(settings), testgen=models)
    run_worker(settings, deps, once=True, max_jobs=1, workspace_ids=[ws])
    with tenant_tx(conn, ws):
        job = conn.execute("SELECT status, attempts, last_error FROM jobs WHERE id = %s", (enq.job_id,)).fetchone()
        rows = conn.execute("SELECT case_type, question, reference_answer, generation FROM eval_cases WHERE dataset_id = %s ORDER BY created_at", (enq.dataset_id,)).fetchall()
        rej = conn.execute("SELECT reason, count(*) AS n FROM testgen_attempts WHERE dataset_id = %s AND outcome = 'rejected' GROUP BY 1 ORDER BY 2 DESC", (enq.dataset_id,)).fetchall()
    print(json.dumps({"job": dict(job), "rejections": {r["reason"]: r["n"] for r in rej}}, indent=2, default=str))
    for r in rows:
        print(f"\n[{r['case_type']}] {r['question']}\n  answer: {r['reference_answer']}\n  critic: {json.dumps(r['generation']['critic'])}")
    print("\nReview these by eye: are the questions natural, the answers right, the multi-hop cases truly two-passage, the unanswerable ones truly unanswerable?")
    return 0 if job["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
