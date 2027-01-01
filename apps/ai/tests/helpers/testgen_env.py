"""Shared harness for Day 14 tests: a corpus, a deterministic scripted model, and a job runner. No network, no real model."""
from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable
from typing import Any

from psycopg import pq

from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.providers.embeddings import HashingEmbeddings
from evalrag_ai.providers.llm import LLMDone
from evalrag_ai.testgen.enqueue import enqueue_generate_testset
from evalrag_ai.testgen.handler import TestgenModels
from evalrag_ai.testgen.prompts import NAMES, load_prompt
from evalrag_ai.testgen.settings import TestgenSettings
from evalrag_ai.worker.handlers.ingest_document import Deps
from evalrag_ai.worker.main import run_worker

PROVIDER, MODEL = "hashing", "hash-test"
SYSTEM_TO_KIND = {load_prompt(n): n for n in NAMES}
_SENTENCE = re.compile(r"[A-Z][^.\n]{30,}\.")

NOUNS = ["billing", "scheduler", "gateway", "archive", "exporter", "indexer", "notifier", "auditor", "resolver", "balancer"]
THINGS = ["ledgers", "snapshots", "receipts", "manifests", "tickets", "sessions", "reports", "tokens", "invoices", "traces"]


def corpus_documents(prefix: str, docs: int = 6, paragraphs: int = 5) -> dict[str, str]:
    """Documents of unique sentences (so every quote is unique in its document) about different subsystems."""
    out: dict[str, str] = {}
    for d in range(docs):
        paras = []
        for p in range(paragraphs):
            n, t = NOUNS[(d + p) % len(NOUNS)], THINGS[(d * 3 + p) % len(THINGS)]
            paras.append(
                f"The {prefix}{d}x{p} {n} subsystem keeps {t} for {7 + d * 5 + p} days before moving them to cold storage. "
                f"Operators of {prefix}{d}x{p} must confirm {t} retention with the {n} owner every {2 + p} weeks. "
                f"A failed {n} run on {prefix}{d}x{p} raises an alert for the {THINGS[(p + 4) % len(THINGS)]} team."
            )
        out[f"{prefix}-doc{d}.txt"] = "\n\n".join(paras)
    return out


def first_sentence(text: str) -> str:
    m = _SENTENCE.search(text)
    assert m, text
    return m.group(0)


def topic(sentence: str) -> str:
    return " ".join(sentence.split()[1:7])


class PolicyLLM:
    """Deterministic stand-in for the generator and critic. Behaviour per prompt kind can be overridden per test.

    An override is `fn(payload, llm) -> str | Exception`. `texts_seen` collects every passage text sent to the model."""

    provider = "scripted"

    def __init__(self, model: str = "policy-1", *, owner=None) -> None:
        self.model = model
        self.requests: list = []
        self.kinds: list[str] = []
        self.overrides: dict[str, Callable[[dict, "PolicyLLM"], Any]] = {}
        self.owner = owner  # when set, every call asserts that no worker transaction is open
        self.hooks: list[Callable[[str, dict], None]] = []
        self.texts_seen: list[str] = []

    def stream(self, request):
        self.requests.append(request)
        kind = SYSTEM_TO_KIND[request.system]
        payload = json.loads(request.user)
        self.kinds.append(kind)
        for key in ("passages", "retrieved"):
            self.texts_seen += [p["text"] for p in payload.get(key, [])]
        if self.owner is not None:
            open_tx = self.owner.execute(
                "SELECT count(*) AS n FROM pg_stat_activity WHERE usename = 'evalrag_worker' AND state IN ('idle in transaction', 'active') AND pid <> pg_backend_pid()"
            ).fetchone()["n"]
            assert open_tx == 0, "a database transaction was open during a model call"
        for h in self.hooks:
            h(kind, payload)
        out = self.overrides.get(kind, getattr(self, "default_" + kind))(payload, self)
        if isinstance(out, Exception):
            raise out
        yield out if isinstance(out, str) else json.dumps(out)
        yield LLMDone(100, 20, "stop")

    # ---- defaults: always a valid, good-quality response
    @staticmethod
    def default_gen_single(payload, _):
        s = first_sentence(payload["passages"][0]["text"])
        return {"question": f"What does the record state about {topic(s)}?", "reference_answer": s, "evidence": [{"passage": 1, "quote": s}]}

    @staticmethod
    def default_gen_multi(payload, _):
        a, b = (first_sentence(p["text"]) for p in payload["passages"][:2])
        return {
            "question": f"How are {topic(a)} and {topic(b)} connected?", "reference_answer": f"{a} {b}",
            "evidence": [{"passage": 1, "quote": a}, {"passage": 2, "quote": b}],
        }

    @staticmethod
    def default_gen_unanswerable(payload, _):
        return {"question": f"Which budget was approved for {topic(first_sentence(payload['passages'][0]['text']))}?"}

    @staticmethod
    def default_critic(payload, _):
        return {
            "answerable": True, "evidence_sufficient": True, "ambiguous": False, "answer_leakage": False, "trivial": False,
            "answer_correct": True, "single_passage_sufficient": payload["case_type"] == "single_hop", "reason": "ok",
        }

    @staticmethod
    def default_critic_unanswerable(payload, _):
        return {"on_topic": True, "answerable": False, "ambiguous": False, "trivial": False, "reason": "ok"}

    @staticmethod
    def default_support(payload, _):
        return {"sufficient": False, "supporting": [], "reason": "not covered"}

    def count(self, kind: str) -> int:
        return self.kinds.count(kind)


def ingest(seed, settings, s3, tenant, docs: dict[str, str]) -> dict[str, uuid.UUID]:
    embedder = HashingEmbeddings(MODEL)
    st = settings.model_copy(update={"embedding_provider": PROVIDER, "embedding_model": MODEL})
    ids = {name: seed.document(tenant, text.encode(), filename=name)[0] for name, text in docs.items()}
    handled = run_worker(st, Deps(st, s3, embedder), once=True, worker_id="w-ingest", workspace_ids=[tenant.ws])
    assert handled == len(docs)
    return ids


def make_tenant(seed, settings, s3, *, prefix: str = "a", docs: int = 6, paragraphs: int = 5):
    t = seed.tenant(provider=PROVIDER, model=MODEL, chunk_size=400, overlap=40)
    seed.owner.execute("INSERT INTO workspace_members (workspace_id, user_id, role) VALUES (%s, %s, 'owner')", (t.ws, t.user))
    ids = ingest(seed, settings, s3, t, corpus_documents(prefix, docs, paragraphs))
    return t, ids


def tg_settings(**kw) -> TestgenSettings:
    return TestgenSettings(_env_file=None, testgen_enabled=True, **kw)


def run_generation(
    owner, worker_conn, settings, s3, tenant, gen, critic=None, *, name: str = "synthetic-1", params: dict | None = None, once_jobs: int = 1,
    tg: TestgenSettings | None = None, worker_id: str = "w-testgen", checkpoint_hook=None,
):
    """Enqueue a generate_testset job for `tenant` and run a worker over it. Returns (enqueue result, job row)."""
    base = {"indexConfigId": str(tenant.cfg), "target": 12, "minPassageChars": 100, "maxCandidates": 200, "maxLlmCalls": 2000, "seed": 7}
    enq = enqueue_generate_testset(worker_conn, tenant.ws, tenant.user, name, {**base, **(params or {})})
    st = settings.model_copy(update={"embedding_provider": PROVIDER, "embedding_model": MODEL})
    deps = Deps(st, s3, HashingEmbeddings(MODEL), testgen=TestgenModels(gen, critic or gen, tg or tg_settings()))
    run_worker(st, deps, once=True, max_jobs=once_jobs, worker_id=worker_id, workspace_ids=[tenant.ws])
    with tenant_tx(owner, tenant.ws):
        job = owner.execute("SELECT * FROM jobs WHERE id = %s", (enq.job_id,)).fetchone()
    return enq, job


def cases(owner, tenant, dataset_id) -> list[dict]:
    with tenant_tx(owner, tenant.ws):
        return owner.execute("SELECT * FROM eval_cases WHERE dataset_id = %s ORDER BY created_at, id", (dataset_id,)).fetchall()


def rejections(owner, tenant, dataset_id) -> dict[str, int]:
    with tenant_tx(owner, tenant.ws):
        rows = owner.execute("SELECT reason, count(*) AS n FROM testgen_attempts WHERE dataset_id = %s AND outcome = 'rejected' GROUP BY reason", (dataset_id,)).fetchall()
    return {r["reason"]: r["n"] for r in rows}
