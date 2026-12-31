"""Chaos harness: real worker processes, killed at random moments, against a real database and object store."""
from __future__ import annotations

import os
import random
import select
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from conftest import Seeder, Tenant

from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.ingestion.pipeline import process_document
from evalrag_ai.storage import ObjectStore

AI_DIR = Path(__file__).resolve().parents[2]
TERMINAL = ("succeeded", "failed", "dead", "canceled")


def document_text(i: int) -> bytes:
    return "\n\n".join(f"Document {i} paragraph {p}. " + "Chaos testing proves that recovery really works. " * 4 for p in range(40)).encode()


@dataclass
class Fleet:
    """Starts and kills worker subprocesses that only touch the given workspaces."""

    env: dict[str, str]
    workspace_ids: list[str]
    procs: list[subprocess.Popen] = field(default_factory=list)

    def start(self, name: str, **extra: str) -> subprocess.Popen:
        env = {**os.environ, **self.env, "WORKER_ID": name, "CHAOS_WORKSPACE_IDS": ",".join(self.workspace_ids), "PYTHONUNBUFFERED": "1", **extra}
        p = subprocess.Popen([sys.executable, str(AI_DIR / "scripts" / "chaos_worker.py")], env=env, cwd=AI_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.procs.append(p)
        return p

    def stop_all(self) -> None:
        for p in self.procs:
            if p.poll() is None:
                p.kill()
            p.wait(timeout=10)


def wait_for_worker_idle(p: subprocess.Popen, timeout: float = 20) -> bytes:
    """Wait for the test-only idle marker after a successful empty queue poll.

    Read only the available pipe bytes, with a bounded deadline. The caller
    can append the remaining stdout after shutdown without losing log checks.
    """
    assert p.stdout is not None
    output = bytearray()
    deadline = time.monotonic() + timeout
    marker = b"CHAOS_WORKER_IDLE\n"
    while (remaining := deadline - time.monotonic()) > 0:
        readable, _, _ = select.select([p.stdout], [], [], remaining)
        if not readable:
            break
        block = os.read(p.stdout.fileno(), 4096)
        if not block:
            break
        output.extend(block)
        if marker in output:
            return bytes(output)
        if len(output) > 128 * 1024:
            raise AssertionError("Excessive worker startup output before readiness")
    raise AssertionError(f"Worker did not reach idle before SIGTERM (exit={p.poll()})")


def job_states(owner, ids) -> list[dict[str, Any]]:
    return owner.execute("SELECT id, status, attempts, locked_by FROM jobs WHERE id = ANY(%s)", (list(ids),)).fetchall()


def wait_until(predicate, timeout: float, interval: float = 0.1) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(interval)
    return False


def seed_documents(seeder: Seeder, t: Tenant, n: int) -> dict:
    docs = {}
    for i in range(n):
        data = document_text(i)
        doc, job = seeder.document(t, data)
        seeder.owner.execute("UPDATE jobs SET max_attempts = 10 WHERE id = %s", (job,))
        docs[doc] = (job, data)
    return docs


def kill_workers_mid_job(fleet: Fleet, owner, job_ids, rounds: int, rng: random.Random, log=print) -> int:
    """Each round: start a worker, wait until it is really running a job, wait a random extra moment, SIGKILL it."""
    kills = 0
    for r in range(rounds):
        if all(j["status"] in TERMINAL for j in job_states(owner, job_ids)):
            break
        p = fleet.start(f"chaos-{r}")
        if not wait_until(lambda: any(j["status"] == "running" and j["locked_by"] == f"chaos-{r}" for j in job_states(owner, job_ids)), 20):
            p.kill()
            continue
        time.sleep(rng.uniform(0.0, 1.2))
        p.send_signal(signal.SIGKILL)
        p.wait(timeout=10)
        kills += 1
        log(f"  round {r + 1}: SIGKILL after a random delay (jobs left: {sum(j['status'] not in TERMINAL for j in job_states(owner, job_ids))})")
    return kills


def verify_recovery(owner, t: Tenant, docs: dict, recipe: dict[str, Any]) -> list[str]:
    """Return a list of problems (empty = every document has exactly the chunks and vectors it should)."""
    problems: list[str] = []
    for doc, (job, data) in docs.items():
        expected = process_document(data, "text/plain", chunk_strategy="recursive", chunk_size=recipe["chunk_size"], chunk_overlap=recipe["chunk_overlap"]).chunks
        with tenant_tx(owner, t.ws):
            rows = owner.execute("SELECT ordinal, char_start, char_end, content_sha256 FROM chunks WHERE document_id = %s ORDER BY ordinal", (doc,)).fetchall()
            emb = owner.execute("SELECT count(*) n FROM chunk_embeddings e JOIN chunks c ON c.id = e.chunk_id WHERE c.document_id = %s", (doc,)).fetchone()["n"]
            status = owner.execute("SELECT status FROM documents WHERE id = %s", (doc,)).fetchone()["status"]
        got = [(r["ordinal"], r["char_start"], r["char_end"], bytes(r["content_sha256"])) for r in rows]
        want = [(c.ordinal, c.start, c.end, c.sha256) for c in expected]
        if got != want:
            problems.append(f"{doc}: chunks differ from the expected set ({len(got)} stored, {len(want)} expected)")
        if emb != len(want):
            problems.append(f"{doc}: {emb} embeddings for {len(want)} chunks")
        if status != "ready":
            problems.append(f"{doc}: document status {status}")
    stuck = [j for j in job_states(owner, [j for j, _ in docs.values()]) if j["status"] != "succeeded"]
    problems += [f"job {j['id']} ended as {j['status']}" for j in stuck]
    return problems


def run_chaos(seeder: Seeder, store: ObjectStore, env: dict[str, str], *, docs: int, rounds: int, seed: int | None = None, log=print) -> dict:
    owner = seeder.owner
    t = seeder.tenant()
    corpus = seed_documents(seeder, t, docs)
    job_ids = [j for j, _ in corpus.values()]
    with tenant_tx(owner, t.ws):  # index_configs is under RLS, so it can only be read inside a tenant transaction
        recipe = owner.execute("SELECT chunk_size, chunk_overlap FROM index_configs WHERE id = %s", (t.cfg,)).fetchone()
    rng = random.Random(seed)
    fleet = Fleet(env, [str(t.ws)])
    try:
        log(f"seeded {docs} documents; killing workers mid-job for up to {rounds} rounds")
        kills = kill_workers_mid_job(fleet, owner, job_ids, rounds, rng, log)
        log("starting a final worker that is left alone; the reaper should recover the orphaned jobs")
        fleet.start("chaos-final")
        done = wait_until(lambda: all(j["status"] in TERMINAL for j in job_states(owner, job_ids)), 120)
    finally:
        fleet.stop_all()
    states = job_states(owner, job_ids)
    problems = ([] if done else ["timed out waiting for the queue to drain"]) + verify_recovery(owner, t, corpus, recipe)
    return {"kills": kills, "jobs": len(job_ids), "retried_jobs": sum(j["attempts"] > 1 for j in states), "total_attempts": sum(j["attempts"] for j in states), "problems": problems}
