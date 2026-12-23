"""Kill real worker processes at random moments and prove that no work is lost or duplicated.

    python scripts/chaos_kill_worker.py --docs 6 --rounds 4 --seed 1

What it does (all inside ONE throw-away workspace it creates, so your real data and jobs are never touched):
  1. creates a workspace + index config that uses the fake embedder, uploads N small documents to your S3 bucket, enqueues jobs;
  2. starts a worker, waits until it is really inside a job, SIGKILLs it after a random delay; repeats for --rounds rounds;
  3. starts one last worker and leaves it alone: its reaper must recover the orphaned jobs;
  4. checks that every document ended up with exactly the chunks and embeddings a clean run would produce, and every job is succeeded;
  5. deletes everything it created (database rows and S3 objects).

Needs: DATABASE_URL_OWNER (to seed and inspect), DATABASE_URL_WORKER and the S3_* settings (same as the worker). No Gemini key.
Exit code 0 = recovery was perfect, 1 = a problem was found, 2 = bad setup.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

AI_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI_DIR / "src"))
sys.path.insert(0, str(AI_DIR / "tests"))  # reuse the same seeding and checking code as the pytest chaos suite

from chaos.harness import run_chaos  # noqa: E402
from conftest import Seeder  # noqa: E402
from evalrag_ai.core.config import load_settings  # noqa: E402
from evalrag_ai.db.tenant import connect  # noqa: E402
from evalrag_ai.storage import ObjectStore, S3Settings  # noqa: E402
from helpers.env import get_env  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", type=int, default=6, help="documents to ingest (default 6)")
    ap.add_argument("--rounds", type=int, default=4, help="how many times to SIGKILL a worker (default 4)")
    ap.add_argument("--seed", type=int, default=None, help="random seed, to repeat a run exactly")
    args = ap.parse_args()

    owner_url, worker_url = get_env("DATABASE_URL_OWNER"), get_env("DATABASE_URL_WORKER")
    if not owner_url or not worker_url:
        print("Set DATABASE_URL_OWNER and DATABASE_URL_WORKER (in the environment or apps/ai/.env).", file=sys.stderr)
        return 2
    settings = load_settings(database_url_worker=worker_url, embedding_provider="fake", embedding_model="fake-model")
    store = ObjectStore(S3Settings.from_worker(settings))
    env = {
        "DATABASE_URL_WORKER": worker_url, "EMBEDDING_PROVIDER": "fake", "EMBEDDING_MODEL": "fake-model",
        "HEARTBEAT_INTERVAL_SECONDS": "0.5", "STALE_JOB_SECONDS": "3", "REAPER_INTERVAL_SECONDS": "1", "RETRY_BASE_SECONDS": "0.2",
        "RETRY_MAX_SECONDS": "1", "WORKER_POLL_INTERVAL_SECONDS": "0.2", "SHUTDOWN_GRACE_SECONDS": "30", "CHAOS_EMBED_DELAY": "0.4",
    }
    owner = connect(owner_url)
    seeder = Seeder(owner, store)
    try:
        result = run_chaos(seeder, store, env, docs=args.docs, rounds=args.rounds, seed=args.seed)
    finally:
        for t in seeder.tenants:  # only objects under this throw-away workspace's prefixes
            _delete_prefix(store, settings.s3_bucket, f"documents/{t.ws}/")
            _delete_prefix(store, settings.s3_bucket, f"parsed/{t.ws}/")
        seeder.cleanup()
        owner.close()
    print(f"\nkills={result['kills']} jobs={result['jobs']} jobs_that_needed_a_retry={result['retried_jobs']} total_attempts={result['total_attempts']}")
    if result["problems"]:
        print("PROBLEMS:")
        for p in result["problems"]:
            print("  -", p)
        return 1
    print("OK: every job succeeded, every document has exactly the chunks and embeddings a clean run produces.")
    return 0


def _delete_prefix(store: ObjectStore, bucket: str, prefix: str) -> None:
    client = store._client  # private on purpose: deleting objects is not something the worker itself ever needs
    try:
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                client.delete_object(Bucket=bucket, Key=obj["Key"])
    except Exception as exc:  # cleanup is best effort
        print(f"could not clean up {prefix}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
