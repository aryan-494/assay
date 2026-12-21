"""Day 5 acceptance check: upload a PDF through the Node API, run the Python worker, verify the result.

Needs: API running with S3 + EMBEDDING_* configured, Postgres, object storage, apps/ai dev dependencies.
Usage (from apps/ai):  python scripts/e2e_ingest.py [--api http://localhost:4000]
The worker is run in-process with `--once` semantics, using the same settings/.env as `python -m evalrag_ai.worker.main`.
"""
from __future__ import annotations

import argparse
import io
import secrets
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

import httpx  # noqa: E402
from helpers.env import get_env  # noqa: E402
from helpers.files import make_pdf  # noqa: E402

from evalrag_ai.core.config import load_settings  # noqa: E402
from evalrag_ai.db.tenant import connect, tenant_tx  # noqa: E402
from evalrag_ai.providers.embeddings import build_embedding_provider  # noqa: E402
from evalrag_ai.storage import ObjectStore, S3Settings  # noqa: E402
from evalrag_ai.worker.handlers.ingest_document import Deps  # noqa: E402
from evalrag_ai.worker.main import run_worker  # noqa: E402

fails = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global fails
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail and not ok else ''}")
    fails += 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:4000")
    base = ap.parse_args().api
    http = httpx.Client(base_url=base, timeout=30)
    marker = f"Zanzibar-{secrets.token_hex(4)}"
    pages = [[f"Assay end to end page {p}. Unique marker {marker}.", *[f"Line {i} discusses retrieval quality and recall metrics." for i in range(30)]] for p in (1, 2)]
    pdf = make_pdf(pages)

    print("== upload through the Day 4 API")
    email = f"e2e-{secrets.token_hex(4)}@example.com"
    r = http.post("/v1/auth/register", json={"email": email, "password": "correct horse battery staple", "displayName": "E2E"})
    auth = {"Authorization": f"Bearer {r.json()['accessToken']}"}
    ws = http.post("/v1/workspaces", headers=auth, json={"name": "E2E Workspace"}).json()
    up = http.post(f"/v1/workspaces/{ws['slug']}/documents", headers=auth, files={"file": ("e2e.pdf", io.BytesIO(pdf), "application/pdf")})
    check("1. PDF upload accepted (202)", up.status_code == 202, str(up.status_code))
    doc_id, job_id = up.json()["document"]["id"], up.json()["job"]["id"]
    check("   job is queued", http.get(f"/v1/workspaces/{ws['slug']}/jobs/{job_id}", headers=auth).json()["status"] == "queued")

    print("== run the Python worker")
    settings = load_settings()
    deps = Deps(settings, ObjectStore(S3Settings.from_worker(settings)), build_embedding_provider(settings))
    owner = connect(get_env("DATABASE_URL_OWNER"))  # type: ignore[arg-type]
    ws_id = owner.execute("SELECT id FROM workspaces WHERE slug = %s", (ws["slug"],)).fetchone()["id"]
    t0 = time.time()
    n = run_worker(settings, deps, once=True, worker_id="e2e-worker", workspace_ids=[ws_id])
    check("2. the worker claimed and processed the job", n == 1, f"processed {n} in {time.time() - t0:.1f}s")

    print("== verify")
    job = http.get(f"/v1/workspaces/{ws['slug']}/jobs/{job_id}", headers=auth).json()
    check("7. job reached 'succeeded' (via the API)", job["status"] == "succeeded", str(job))
    doc = http.get(f"/v1/workspaces/{ws['slug']}/documents/{doc_id}", headers=auth).json()
    check("6. document is ready (via the API)", doc["status"] == "ready", str(doc.get("status")))
    check("   index status ready with chunks", bool(doc["indexes"]) and doc["indexes"][0]["status"] == "ready" and doc["indexes"][0]["chunkCount"] > 0)

    with tenant_tx(owner, ws_id):
        d = owner.execute("SELECT parsed_text_key, page_count FROM documents WHERE id = %s", (doc_id,)).fetchone()
        chunks = owner.execute("SELECT content, char_start, char_end FROM chunks WHERE document_id = %s ORDER BY ordinal", (doc_id,)).fetchall()
        emb = owner.execute("SELECT count(*) n, min(vector_dims(embedding)) dim FROM chunk_embeddings WHERE workspace_id = %s", (ws_id,)).fetchone()
    parsed = deps.store._client.get_object(Bucket=settings.s3_bucket, Key=d["parsed_text_key"])["Body"].read().decode()
    check("3. text extracted correctly", marker in parsed and d["page_count"] == 2)
    check("4. chunk offsets are valid (content == text[start:end])", len(chunks) > 1 and all(c["content"] == parsed[c["char_start"] : c["char_end"]] for c in chunks))
    check("5. one 768-dim embedding per chunk", emb["n"] == len(chunks) and emb["dim"] == 768, str(dict(emb)))

    print()
    print("ALL E2E CHECKS PASSED" if fails == 0 else f"{fails} E2E CHECK(S) FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
