"""generate_testset end to end: real PostgreSQL, real ingestion and retrieval, real worker loop. Only the models are scripted."""
from __future__ import annotations

import pytest

from evalrag_ai.db.tenant import tenant_tx
from helpers.testgen_env import PolicyLLM, cases, make_tenant, rejections, run_generation

pytestmark = pytest.mark.integration


@pytest.fixture()
def env(seed, settings, s3, owner, worker_conn):
    t, docs = make_tenant(seed, settings, s3)
    return t, docs


def go(env, owner, worker_conn, settings, s3, gen=None, critic=None, **kw):
    t, _ = env
    return run_generation(owner, worker_conn, settings, s3, t, gen or PolicyLLM(owner=owner), critic, **kw)


def test_generates_all_three_types_as_pending_candidates(env, owner, worker_conn, settings, s3):
    t, docs = env
    gen = PolicyLLM(owner=owner)  # asserts: no database transaction is open during any model call
    enq, job = go(env, owner, worker_conn, settings, s3, gen)
    assert job["status"] == "succeeded", job["last_error"]
    rows = cases(owner, t, enq.dataset_id)
    by_type = {k: sum(r["case_type"] == k for r in rows) for k in ("single_hop", "multi_hop", "unanswerable")}
    assert by_type == {"single_hop": 6, "multi_hop": 4, "unanswerable": 2}  # target 12 at 50/30/20 -> largest-remainder split
    assert all(r["review_status"] == "pending" and r["reviewed_by"] is None for r in rows)  # never trusted automatically
    assert "stop=target_reached" in job["last_error"]
    for r in rows:
        g = r["generation"]
        assert g["version"] == 1 and g["jobId"] == str(job["id"]) and g["promptVersion"] == "v1"
        assert g["critic"] and g["indexConfigId"] == str(t.cfg) and "questionKey" in g
        assert (r["reference_answer"] is None) == (r["case_type"] == "unanswerable")


def test_evidence_is_exact_span_of_the_parsed_document(env, owner, worker_conn, settings, s3):
    t, docs = env
    enq, _ = go(env, owner, worker_conn, settings, s3)
    with tenant_tx(owner, t.ws):
        ev = owner.execute(
            """SELECT e.*, d.parsed_text_key, d.parse_version AS dpv, c.case_type FROM eval_case_evidence e
               JOIN documents d ON d.id = e.document_id JOIN eval_cases c ON c.id = e.case_id WHERE c.dataset_id = %s""",
            (enq.dataset_id,),
        ).fetchall()
    assert ev
    for e in ev:
        text = s3.get_bytes_bounded(e["parsed_text_key"], max_bytes=10_000_000).decode()
        assert text[e["char_start"] : e["char_end"]] == e["evidence_text"]
        assert text.count(e["evidence_text"]) == 1  # unambiguous
        assert e["parse_version"] == e["dpv"]
    multi = [e for e in ev if e["case_type"] == "multi_hop"]
    per_case: dict = {}
    for e in multi:
        per_case.setdefault(e["case_id"], []).append(e)
    assert per_case and all(len(v) >= 2 for v in per_case.values())  # multi-hop evidence has two or more spans


def test_documents_are_not_overrepresented(env, owner, worker_conn, settings, s3):
    t, docs = env
    enq, _ = go(env, owner, worker_conn, settings, s3, params={"target": 24, "maxDocShare": 0.25})
    rows = cases(owner, t, enq.dataset_id)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["generation"]["anchorDocumentId"]] = counts.get(r["generation"]["anchorDocumentId"], 0) + 1
    assert len(rows) == 24 and len(counts) == len(docs)  # every document contributes
    assert max(counts.values()) <= 6  # cap = ceil(24 * 0.25)


def test_model_calls_are_accounted_per_job(env, owner, worker_conn, settings, s3):
    t, _ = env
    gen = PolicyLLM(owner=owner)
    enq, job = go(env, owner, worker_conn, settings, s3, gen)
    with tenant_tx(owner, t.ws):
        rows = owner.execute("SELECT purpose, count(*) AS n, sum(input_tokens) AS i FROM llm_calls WHERE job_id = %s GROUP BY purpose", (job["id"],)).fetchall()
    got = {r["purpose"]: r["n"] for r in rows}
    assert sum(got.values()) == len(gen.requests)  # one row per model call, none lost, none invented
    assert got["testgen"] == gen.count("gen_single") + gen.count("gen_multi") + gen.count("gen_unanswerable")
    assert got["judge"] == gen.count("critic") + gen.count("critic_unanswerable") + gen.count("support")
    assert set(got) == {"testgen", "judge"}
    assert f"calls={len(gen.requests)}" in job["last_error"]


def test_rerun_after_success_makes_no_model_calls_and_no_duplicates(env, owner, worker_conn, settings, s3):
    t, _ = env
    gen = PolicyLLM(owner=owner)
    enq, _ = go(env, owner, worker_conn, settings, s3, gen)
    before = len(cases(owner, t, enq.dataset_id))
    n_calls = len(gen.requests)
    _, job2 = go(env, owner, worker_conn, settings, s3, gen, worker_id="w-second")  # same dataset name: a second job
    assert job2["status"] == "succeeded"
    assert len(cases(owner, t, enq.dataset_id)) == before and len(gen.requests) == n_calls
    assert "stop=target_reached" in job2["last_error"]


def test_partial_run_on_call_budget_then_resume_completes(env, owner, worker_conn, settings, s3):
    t, _ = env
    gen = PolicyLLM(owner=owner)
    enq, job1 = go(env, owner, worker_conn, settings, s3, gen, params={"maxLlmCalls": 9})
    assert job1["status"] == "succeeded" and "stop=model_call_budget" in job1["last_error"]
    assert len(gen.requests) == 9  # the bound is exact, never exceeded
    first = len(cases(owner, t, enq.dataset_id))
    assert 0 < first < 12
    _, job2 = go(env, owner, worker_conn, settings, s3, gen, worker_id="w-resume")
    rows = cases(owner, t, enq.dataset_id)
    assert len(rows) == 12 and "stop=target_reached" in job2["last_error"]
    keys = [r["generation"]["questionKey"] for r in rows]
    assert len(set(keys)) == len(keys)
    import json as _json

    anchors = [_json.loads(r.user)["passages"][0]["text"] for r, k in zip(gen.requests, gen.kinds) if k == "gen_single"]
    assert len(anchors) == len(set(anchors))  # the resumed job never regenerated a candidate that was already decided


def test_budget_counts_calls_of_earlier_attempts_of_the_same_job(env, owner, worker_conn, settings, s3):
    """A retried job must not get a fresh budget: the cap applies to the job across attempts."""
    t, _ = env
    from evalrag_ai.testgen.llmcall import Ledger
    import time, uuid

    gen = PolicyLLM(owner=owner)
    enq, job = go(env, owner, worker_conn, settings, s3, gen, params={"maxLlmCalls": 6})
    with tenant_tx(worker_conn, t.ws):
        ledger = Ledger(worker_conn, t.ws, job["id"], 6, time.monotonic() + 60, worker_id="w-after")
    assert ledger.calls == 6


def test_provider_failures_consume_the_durable_call_budget(env, owner, worker_conn, settings, s3):
    from evalrag_ai.providers.llm import LLMBlocked

    t, _ = env
    gen = PolicyLLM(owner=owner)
    gen.overrides["gen_single"] = lambda *_: LLMBlocked("blocked")
    enq, job = go(env, owner, worker_conn, settings, s3, gen, params={
        "target": 4, "mix": {"single_hop": 1, "multi_hop": 0, "unanswerable": 0}, "maxLlmCalls": 2,
    })
    assert job["status"] == "succeeded" and "stop=model_call_budget" in job["last_error"]
    assert len(gen.requests) == 2
    assert cases(owner, t, enq.dataset_id) == []
    with tenant_tx(owner, t.ws):
        rows = owner.execute("SELECT input_tokens, output_tokens, latency_ms, price_known FROM llm_calls WHERE job_id = %s", (job["id"],)).fetchall()
    assert len(rows) == 2
    assert all(r["input_tokens"] == r["output_tokens"] == 0 and r["latency_ms"] is None and not r["price_known"] for r in rows)


def test_max_candidates_bound(env, owner, worker_conn, settings, s3):
    t, _ = env
    enq, job = go(env, owner, worker_conn, settings, s3, params={"maxCandidates": 3, "target": 12})
    assert "stop=max_candidates" in job["last_error"]
    with tenant_tx(owner, t.ws):
        n = owner.execute("SELECT count(*) AS n FROM testgen_attempts WHERE dataset_id = %s", (enq.dataset_id,)).fetchone()["n"]
    assert n == 3
