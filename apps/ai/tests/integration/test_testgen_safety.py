"""generate_testset: rejection of bad evidence and bad model output, de-duplication, failures, recovery, isolation."""
from __future__ import annotations

import json
import uuid

import pytest
from psycopg.types.json import Jsonb

from evalrag_ai.db.tenant import connect, tenant_tx
from evalrag_ai.providers.llm import LLMBadResponse, LLMBlocked, LLMUnavailable
from evalrag_ai.testgen import store
from evalrag_ai.testgen.enqueue import enqueue_generate_testset
from evalrag_ai.testgen.errors import DatasetUnavailable, TestgenPayloadError
from evalrag_ai.worker.reaper import reap_stale_jobs
from helpers.env import get_env
from helpers.testgen_env import (
    MODEL, PROVIDER, PolicyLLM, cases, corpus_documents, first_sentence, ingest, make_tenant, rejections, run_generation, tg_settings, topic,
)

pytestmark = pytest.mark.integration
SINGLE = {"mix": {"single_hop": 1, "multi_hop": 0, "unanswerable": 0}, "target": 4}
MULTI = {"mix": {"single_hop": 0, "multi_hop": 1, "unanswerable": 0}, "target": 4}
UNANS = {"mix": {"single_hop": 0, "multi_hop": 0, "unanswerable": 1}, "target": 4}


@pytest.fixture()
def env(seed, settings, s3):
    return make_tenant(seed, settings, s3)


def gen_run(env, owner, worker_conn, settings, s3, gen, critic=None, **kw):
    t, _ = env
    return run_generation(owner, worker_conn, settings, s3, t, gen, critic, **kw)


# ----------------------------------------------------------------------------------------------- evidence

def _quote_override(fn):
    def override(payload, llm):
        s = first_sentence(payload["passages"][0]["text"])
        return {"question": f"What does the record state about {topic(s)}?", "reference_answer": s, "evidence": fn(s, payload)}
    return override


@pytest.mark.parametrize("name,fn,reason", [
    ("fabricated", lambda s, p: [{"passage": 1, "quote": s.replace("subsystem", "microservice")}], "evidence_fabricated"),
    ("too_short", lambda s, p: [{"passage": 1, "quote": s[:12].strip()}], "evidence_too_short"),
    ("overlap", lambda s, p: [{"passage": 1, "quote": s}, {"passage": 1, "quote": s[:40].strip()}], "evidence_overlap"),
    ("whitespace_altered", lambda s, p: [{"passage": 1, "quote": s.replace(" ", "  ", 1)}], "evidence_fabricated"),
])
def test_invalid_evidence_is_rejected_and_nothing_is_stored(env, owner, worker_conn, settings, s3, name, fn, reason):
    gen = PolicyLLM(owner=owner)
    gen.overrides["gen_single"] = _quote_override(fn)
    enq, job = gen_run(env, owner, worker_conn, settings, s3, gen, params=SINGLE)
    assert cases(owner, env[0], enq.dataset_id) == []
    assert rejections(owner, env[0], enq.dataset_id).get(reason, 0) > 0
    assert gen.count("critic") == 0  # rejected before any critic spend


@pytest.mark.parametrize("name,payload", [
    ("passage_out_of_range", lambda s: {"question": "What is retained for how long here?", "reference_answer": s, "evidence": [{"passage": 5, "quote": s}]}),
    ("extra_field", lambda s: {"question": "What is retained for how long here?", "reference_answer": s, "evidence": [{"passage": 1, "quote": s}], "note": "x"}),
    ("missing_evidence", lambda s: {"question": "What is retained for how long here?", "reference_answer": s}),
    ("evidence_not_list", lambda s: {"question": "What is retained for how long here?", "reference_answer": s, "evidence": "x"}),
    ("bool_passage", lambda s: {"question": "What is retained for how long here?", "reference_answer": s, "evidence": [{"passage": True, "quote": s}]}),
])
def test_malformed_generator_output_is_rejected(env, owner, worker_conn, settings, s3, name, payload):
    gen = PolicyLLM(owner=owner)
    gen.overrides["gen_single"] = lambda p, _: payload(first_sentence(p["passages"][0]["text"]))
    enq, _ = gen_run(env, owner, worker_conn, settings, s3, gen, params={**SINGLE, "repairAttempts": 0})
    assert cases(owner, env[0], enq.dataset_id) == []
    assert rejections(owner, env[0], enq.dataset_id).get("malformed_model_output", 0) == 4 * 3 or rejections(owner, env[0], enq.dataset_id).get("malformed_model_output", 0) > 0


def test_ambiguous_quote_that_repeats_in_the_document_is_rejected(seed, settings, s3, owner, worker_conn):
    boiler = "Every maintenance window is announced to all registered operators well in advance."
    docs = {f"b{d}.txt": "\n\n".join(f"Paragraph {p} of unit {d} covers the retention routine number {d * 10 + p} in detail. {boiler}" for p in range(5)) for d in range(4)}
    t = seed.tenant(provider=PROVIDER, model=MODEL, chunk_size=400, overlap=40)
    seed.owner.execute("INSERT INTO workspace_members (workspace_id, user_id, role) VALUES (%s, %s, 'owner')", (t.ws, t.user))
    ingest(seed, settings, s3, t, docs)
    gen = PolicyLLM(owner=owner)
    gen.overrides["gen_single"] = _quote_override(lambda s, p: [{"passage": 1, "quote": boiler}])
    enq, _ = run_generation(owner, worker_conn, settings, s3, t, gen, params=SINGLE)
    assert cases(owner, t, enq.dataset_id) == []
    assert rejections(owner, t, enq.dataset_id).get("evidence_ambiguous", 0) > 0


def test_multi_hop_must_use_every_passage(env, owner, worker_conn, settings, s3):
    gen = PolicyLLM(owner=owner)

    def only_first(payload, _):
        a = first_sentence(payload["passages"][0]["text"])
        return {"question": f"What is stated about {topic(a)} here?", "reference_answer": a, "evidence": [{"passage": 1, "quote": a}]}

    gen.overrides["gen_multi"] = only_first
    enq, _ = gen_run(env, owner, worker_conn, settings, s3, gen, params=MULTI)
    assert cases(owner, env[0], enq.dataset_id) == []
    assert rejections(owner, env[0], enq.dataset_id).get("evidence_not_multi_passage", 0) > 0


def test_single_hop_cannot_cite_two_passages(env, owner, worker_conn, settings, s3):
    gen = PolicyLLM(owner=owner)
    gen.overrides["gen_single"] = lambda p, _: {"question": "What is retained for how long here?", "reference_answer": "x" * 30, "evidence": [{"passage": 1, "quote": first_sentence(p["passages"][0]["text"])}, {"passage": 2, "quote": "y" * 30}]}
    enq, _ = gen_run(env, owner, worker_conn, settings, s3, gen, params={**SINGLE, "repairAttempts": 0})
    assert cases(owner, env[0], enq.dataset_id) == []


@pytest.mark.parametrize("bad", ["What does the passage say about retention periods?", "Why?", "According to the text, what is retained?"])
def test_context_dependent_or_trivial_questions_never_reach_the_critic(env, owner, worker_conn, settings, s3, bad):
    gen = PolicyLLM(owner=owner)

    def gen_bad(payload, _):
        s = first_sentence(payload["passages"][0]["text"])
        return {"question": bad, "reference_answer": s, "evidence": [{"passage": 1, "quote": s}]}

    gen.overrides["gen_single"] = gen_bad
    enq, _ = gen_run(env, owner, worker_conn, settings, s3, gen, params=SINGLE)
    assert cases(owner, env[0], enq.dataset_id) == [] and gen.count("critic") == 0


def test_answer_leaked_into_question_is_rejected(env, owner, worker_conn, settings, s3):
    gen = PolicyLLM(owner=owner)

    def leak(payload, _):
        s = first_sentence(payload["passages"][0]["text"])
        return {"question": f"Is it true that {s[:-1]}?", "reference_answer": s, "evidence": [{"passage": 1, "quote": s}]}

    gen.overrides["gen_single"] = leak
    enq, _ = gen_run(env, owner, worker_conn, settings, s3, gen, params=SINGLE)
    assert cases(owner, env[0], enq.dataset_id) == []
    assert rejections(owner, env[0], enq.dataset_id).get("question_leaks_answer", 0) > 0


# ----------------------------------------------------------------------------------------------- critic

@pytest.mark.parametrize("response", [
    "not json at all", "[]", "{}", json.dumps({"answerable": "true"}), '{"answerable": true, "answerable": true}',
    json.dumps({"answerable": True, "evidence_sufficient": True, "ambiguous": False, "answer_leakage": False, "trivial": False, "answer_correct": True, "single_passage_sufficient": True}),  # no reason
    json.dumps({"answerable": 1, "evidence_sufficient": True, "ambiguous": False, "answer_leakage": False, "trivial": False, "answer_correct": True, "single_passage_sufficient": True, "reason": "ok"}),
    json.dumps({"answerable": True, "evidence_sufficient": True, "ambiguous": False, "answer_leakage": False, "trivial": False, "answer_correct": True, "single_passage_sufficient": True, "reason": "ok", "approved": True}),
    json.dumps({"answerable": True, "evidence_sufficient": True, "ambiguous": "false", "answer_leakage": False, "trivial": False, "answer_correct": True, "single_passage_sufficient": True, "reason": "ok"}),
])
def test_a_malformed_critic_response_never_approves(env, owner, worker_conn, settings, s3, response):
    gen = PolicyLLM(owner=owner)
    gen.overrides["critic"] = lambda p, _: response
    enq, _ = gen_run(env, owner, worker_conn, settings, s3, gen, params=SINGLE)
    assert cases(owner, env[0], enq.dataset_id) == []
    r = rejections(owner, env[0], enq.dataset_id)
    assert r and set(r) == {"malformed_critic"}
    assert gen.count("critic") == 2 * sum(r.values())  # exactly one bounded repair per candidate


def test_critic_repair_is_bounded_and_names_only_the_error_category(env, owner, worker_conn, settings, s3):
    gen = PolicyLLM(owner=owner)
    seen = []
    gen.overrides["critic"] = lambda p, _: (seen.append(p.get("format_error")), "garbage SECRET-MARKER")[1]
    gen_run(env, owner, worker_conn, settings, s3, gen, params={**SINGLE, "repairAttempts": 2})
    assert set(seen) == {None, "invalid_json"} and seen.count("invalid_json") == 2 * seen.count(None)
    assert all("SECRET-MARKER" not in json.dumps(r.user) for r in gen.requests)  # model output is never echoed back


def test_critic_can_succeed_after_a_repair(env, owner, worker_conn, settings, s3):
    gen = PolicyLLM(owner=owner)
    state = {"n": 0}

    def flaky(payload, llm):
        state["n"] += 1
        return "oops" if payload.get("format_error") is None else PolicyLLM.default_critic(payload, llm)

    gen.overrides["critic"] = flaky
    enq, _ = gen_run(env, owner, worker_conn, settings, s3, gen, params=SINGLE)
    assert len(cases(owner, env[0], enq.dataset_id)) == 4


@pytest.mark.parametrize("flag,value,reason", [
    ("answerable", False, "critic_not_answerable"), ("evidence_sufficient", False, "critic_evidence_insufficient"),
    ("ambiguous", True, "critic_ambiguous"), ("answer_leakage", True, "critic_answer_leakage"), ("trivial", True, "critic_trivial"),
    ("answer_correct", False, "critic_answer_incorrect"),
])
def test_each_critic_dimension_can_reject(env, owner, worker_conn, settings, s3, flag, value, reason):
    gen = PolicyLLM(owner=owner)
    gen.overrides["critic"] = lambda p, llm: {**PolicyLLM.default_critic(p, llm), flag: value}
    enq, _ = gen_run(env, owner, worker_conn, settings, s3, gen, params=SINGLE)
    assert cases(owner, env[0], enq.dataset_id) == []
    assert set(rejections(owner, env[0], enq.dataset_id)) == {reason}


def test_multi_hop_rejected_when_one_passage_is_enough(env, owner, worker_conn, settings, s3):
    gen = PolicyLLM(owner=owner)
    gen.overrides["critic"] = lambda p, llm: {**PolicyLLM.default_critic(p, llm), "single_passage_sufficient": True}
    enq, _ = gen_run(env, owner, worker_conn, settings, s3, gen, params=MULTI)
    assert cases(owner, env[0], enq.dataset_id) == []
    assert set(rejections(owner, env[0], enq.dataset_id)) == {"critic_not_multi_hop"}


def test_critic_can_be_a_different_model_from_the_generator(env, owner, worker_conn, settings, s3):
    gen, critic = PolicyLLM("gen-model", owner=owner), PolicyLLM("critic-model", owner=owner)
    enq, job = gen_run(env, owner, worker_conn, settings, s3, gen, critic, params=SINGLE)
    assert gen.count("critic") == 0 and critic.count("critic") == 4 and critic.count("gen_single") == 0
    g = cases(owner, env[0], enq.dataset_id)[0]["generation"]
    assert g["generator"]["model"] == "gen-model" and g["criticModel"]["model"] == "critic-model"
    with tenant_tx(owner, env[0].ws):
        models = {r["model"] for r in owner.execute("SELECT model FROM llm_calls WHERE job_id = %s", (job["id"],)).fetchall()}
    assert models == {"gen-model", "critic-model"}


# ----------------------------------------------------------------------------------------------- unanswerable

def test_unanswerable_accepted_only_after_retrieval_and_judge(env, owner, worker_conn, settings, s3):
    gen = PolicyLLM(owner=owner)
    shown = []
    gen.overrides["support"] = lambda p, llm: (shown.append(p["passages"]), PolicyLLM.default_support(p, llm))[1]
    enq, _ = gen_run(env, owner, worker_conn, settings, s3, gen, params=UNANS)
    rows = cases(owner, env[0], enq.dataset_id)
    assert len(rows) == 4 and all(r["reference_answer"] is None for r in rows)
    assert all(len(s) > 1 for s in shown)  # retrieval returned corpus passages, not only the topic passage
    for r in rows:
        g = r["generation"]
        assert g["support"]["sufficient"] is False and g["retrieval"]["informationalOnly"] is True and g["retrieval"]["returned"] > 0
    with tenant_tx(owner, env[0].ws):
        n = owner.execute("SELECT count(*) AS n FROM eval_case_evidence WHERE case_id = ANY(%s)", ([r["id"] for r in rows],)).fetchone()["n"]
    assert n == 0


def test_question_the_corpus_can_answer_is_not_accepted_as_unanswerable(env, owner, worker_conn, settings, s3):
    gen = PolicyLLM(owner=owner)
    gen.overrides["support"] = lambda p, _: {"sufficient": True, "supporting": [1], "reason": "stated in passage 1"}
    enq, _ = gen_run(env, owner, worker_conn, settings, s3, gen, params=UNANS)
    assert cases(owner, env[0], enq.dataset_id) == []
    assert set(rejections(owner, env[0], enq.dataset_id)) == {"answerable_from_corpus"}
    assert gen.count("critic_unanswerable") == 0


def test_low_retrieval_scores_alone_do_not_prove_unanswerability(env, owner, worker_conn, settings, s3):
    """Retrieval here returns weak matches, yet the judge says the question IS answerable: it must be rejected."""
    gen = PolicyLLM(owner=owner)
    gen.overrides["gen_unanswerable"] = lambda p, _: {"question": "Zzyzx quux frobnicate wibble wobble?"}  # matches nothing: scores are minimal
    gen.overrides["support"] = lambda p, _: {"sufficient": True, "supporting": [1], "reason": "yes"}
    enq, _ = gen_run(env, owner, worker_conn, settings, s3, gen, params=UNANS)
    assert cases(owner, env[0], enq.dataset_id) == []


@pytest.mark.parametrize("support", [
    "garbage", {"sufficient": True, "supporting": [], "reason": "x"}, {"sufficient": False, "supporting": [1], "reason": "x"},
    {"sufficient": False, "supporting": [99], "reason": "x"}, {"sufficient": "no", "supporting": [], "reason": "x"},
])
def test_malformed_or_incoherent_support_judgement_rejects(env, owner, worker_conn, settings, s3, support):
    gen = PolicyLLM(owner=owner)
    gen.overrides["support"] = lambda p, _: support
    enq, _ = gen_run(env, owner, worker_conn, settings, s3, gen, params={**UNANS, "repairAttempts": 0})
    assert cases(owner, env[0], enq.dataset_id) == []
    assert set(rejections(owner, env[0], enq.dataset_id)) <= {"malformed_critic", "answerable_from_corpus"}


@pytest.mark.parametrize("flag,value,reason", [("on_topic", False, "critic_off_topic"), ("answerable", True, "critic_answerable"), ("ambiguous", True, "critic_ambiguous"), ("trivial", True, "critic_trivial")])
def test_unanswerable_critic_dimensions(env, owner, worker_conn, settings, s3, flag, value, reason):
    gen = PolicyLLM(owner=owner)
    gen.overrides["critic_unanswerable"] = lambda p, llm: {**PolicyLLM.default_critic_unanswerable(p, llm), flag: value}
    enq, _ = gen_run(env, owner, worker_conn, settings, s3, gen, params=UNANS)
    assert cases(owner, env[0], enq.dataset_id) == [] and set(rejections(owner, env[0], enq.dataset_id)) == {reason}


# ----------------------------------------------------------------------------------------------- dedup

def test_exact_duplicate_questions_are_collapsed(env, owner, worker_conn, settings, s3):
    gen = PolicyLLM(owner=owner)

    def same(payload, _):
        s = first_sentence(payload["passages"][0]["text"])
        return {"question": "  What is the retention period for archived items??  ", "reference_answer": s, "evidence": [{"passage": 1, "quote": s}]}

    gen.overrides["gen_single"] = same
    enq, _ = gen_run(env, owner, worker_conn, settings, s3, gen, params=SINGLE)
    assert len(cases(owner, env[0], enq.dataset_id)) == 1
    assert rejections(owner, env[0], enq.dataset_id)["duplicate_exact"] >= 1
    assert gen.count("critic") == 1  # duplicates are rejected before any critic spend


def _near_duplicate(counter=[0]):
    def fn(payload, _):
        counter[0] += 1
        s = first_sentence(payload["passages"][0]["text"])
        return {"question": f"Describe retention schedule archived items operators confirm alert escalation policy variant{counter[0]}", "reference_answer": s, "evidence": [{"passage": 1, "quote": s}]}
    return fn


def test_semantic_duplicates_are_rejected_at_the_configured_threshold(env, owner, worker_conn, settings, s3):
    gen = PolicyLLM(owner=owner)
    gen.overrides["gen_single"] = _near_duplicate([0])
    enq, _ = gen_run(env, owner, worker_conn, settings, s3, gen, params={**SINGLE, "dedup": {"semanticThreshold": 0.8}})
    rows = cases(owner, env[0], enq.dataset_id)
    assert len(rows) == 1 and rejections(owner, env[0], enq.dataset_id).get("duplicate_semantic", 0) >= 1


def test_semantic_dedup_can_be_disabled_and_threshold_is_what_decides(env, owner, worker_conn, settings, s3):
    gen = PolicyLLM(owner=owner)
    gen.overrides["gen_single"] = _near_duplicate([0])
    enq, _ = gen_run(env, owner, worker_conn, settings, s3, gen, params={**SINGLE, "dedup": {"semanticThreshold": None}})
    rows = cases(owner, env[0], enq.dataset_id)
    assert len(rows) == 4  # exact keys differ, and semantic dedup is off
    assert all(r["generation"]["dedup"]["nearestSimilarity"] is None for r in rows)


def test_nearest_similarity_is_recorded_for_calibration(env, owner, worker_conn, settings, s3):
    gen = PolicyLLM(owner=owner)
    enq, _ = gen_run(env, owner, worker_conn, settings, s3, gen, params=SINGLE)
    sims = [r["generation"]["dedup"]["nearestSimilarity"] for r in cases(owner, env[0], enq.dataset_id)]
    assert sims[0] is None and all(isinstance(s, float) for s in sims[1:])


# ----------------------------------------------------------------------------------------------- failures

def test_blocked_and_bad_provider_responses_reject_one_candidate_and_continue(env, owner, worker_conn, settings, s3):
    gen = PolicyLLM(owner=owner)
    calls = {"n": 0}

    def sometimes(payload, llm):
        calls["n"] += 1
        if calls["n"] == 1:
            return LLMBlocked("blocked")
        if calls["n"] == 2:
            return LLMBadResponse("bad")
        return PolicyLLM.default_gen_single(payload, llm)

    gen.overrides["gen_single"] = sometimes
    enq, job = gen_run(env, owner, worker_conn, settings, s3, gen, params=SINGLE)
    assert job["status"] == "succeeded" and len(cases(owner, env[0], enq.dataset_id)) == 4
    r = rejections(owner, env[0], enq.dataset_id)
    assert r["llm_blocked"] == 1 and r["llm_bad_response"] == 1


def test_transient_provider_errors_skip_the_candidate_without_deciding_it(env, owner, worker_conn, settings, s3):
    gen = PolicyLLM(owner=owner)
    calls = {"n": 0}

    def flaky(payload, llm):
        calls["n"] += 1
        return LLMUnavailable("down") if calls["n"] in (1, 2) else PolicyLLM.default_gen_single(payload, llm)

    gen.overrides["gen_single"] = flaky
    enq, job = gen_run(env, owner, worker_conn, settings, s3, gen, params=SINGLE)
    assert job["status"] == "succeeded" and len(cases(owner, env[0], enq.dataset_id)) == 4
    assert rejections(owner, env[0], enq.dataset_id) == {}  # an outage is not a verdict on the candidate


def test_persistent_provider_failure_retries_the_job_and_keeps_progress(env, owner, worker_conn, settings, s3):
    t, _ = env
    gen = PolicyLLM(owner=owner)
    calls = {"n": 0}

    def dies_after_two(payload, llm):
        calls["n"] += 1
        return PolicyLLM.default_gen_single(payload, llm) if calls["n"] <= 2 else LLMUnavailable("down")

    gen.overrides["gen_single"] = dies_after_two
    tg = tg_settings(testgen_max_consecutive_provider_failures=3)
    enq, job = gen_run(env, owner, worker_conn, settings, s3, gen, params=SINGLE, tg=tg)
    assert job["status"] == "queued" and job["attempts"] == 1 and "temporary" in (job["last_error"] or "") or "failed repeatedly" in (job["last_error"] or "")
    assert len(cases(owner, t, enq.dataset_id)) == 2  # what was accepted stays
    gen.overrides.pop("gen_single")  # the provider recovers
    with tenant_tx(owner, t.ws):
        owner.execute("UPDATE jobs SET run_after = now() WHERE id = %s", (job["id"],))
    from evalrag_ai.providers.embeddings import HashingEmbeddings
    from evalrag_ai.testgen.handler import TestgenModels
    from evalrag_ai.worker.handlers.ingest_document import Deps
    from evalrag_ai.worker.main import run_worker

    st = settings.model_copy(update={"embedding_provider": PROVIDER, "embedding_model": MODEL})
    run_worker(st, Deps(st, s3, HashingEmbeddings(MODEL), testgen=TestgenModels(gen, gen, tg)), once=True, worker_id="w-after", workspace_ids=[t.ws])
    with tenant_tx(owner, t.ws):
        job2 = owner.execute("SELECT * FROM jobs WHERE id = %s", (job["id"],)).fetchone()
    assert job2["status"] == "succeeded" and job2["attempts"] == 2
    assert len(cases(owner, t, enq.dataset_id)) == 4


def test_a_lost_job_cannot_write_and_a_recovered_job_resumes(env, owner, worker_conn, settings, s3):
    """The reaper hands the job to someone else mid-run: the stale worker must write nothing more and not touch the job row."""
    t, _ = env
    gen = PolicyLLM(owner=owner)

    def steal(kind, payload):
        if kind == "critic" and gen.count("critic") == 3:
            with tenant_tx(owner, t.ws):
                owner.execute("UPDATE jobs SET locked_by = 'someone-else' WHERE type = 'generate_testset' AND workspace_id = %s", (t.ws,))

    gen.hooks.append(steal)
    enq, job = gen_run(env, owner, worker_conn, settings, s3, gen, params=SINGLE)
    assert job["status"] == "running" and job["locked_by"] == "someone-else"  # the stale worker did not overwrite it
    assert len(cases(owner, t, enq.dataset_id)) == 2  # the 3rd critic verdict arrived after the theft and was NOT stored
    # the real owner dies; the reaper recovers the job; a new worker finishes it
    with tenant_tx(owner, t.ws):
        owner.execute("UPDATE jobs SET heartbeat_at = now() - interval '10 minutes' WHERE id = %s", (job["id"],))
    reaped = reap_stale_jobs(worker_conn, stale_after=60, base=0.01, cap=0.02, types=("generate_testset",), workspace_ids=[t.ws])
    assert [r.status for r in reaped] == ["queued"]
    gen.hooks.clear()
    with tenant_tx(owner, t.ws):
        owner.execute("UPDATE jobs SET run_after = now() WHERE id = %s", (job["id"],))
    from evalrag_ai.providers.embeddings import HashingEmbeddings
    from evalrag_ai.testgen.handler import TestgenModels
    from evalrag_ai.worker.handlers.ingest_document import Deps
    from evalrag_ai.worker.main import run_worker

    st = settings.model_copy(update={"embedding_provider": PROVIDER, "embedding_model": MODEL})
    run_worker(st, Deps(st, s3, HashingEmbeddings(MODEL), testgen=TestgenModels(gen, gen, tg_settings())), once=True, worker_id="w-new", workspace_ids=[t.ws])
    with tenant_tx(owner, t.ws):
        done = owner.execute("SELECT status, attempts FROM jobs WHERE id = %s", (job["id"],)).fetchone()
    assert done["status"] == "succeeded" and done["attempts"] == 2
    rows = cases(owner, t, enq.dataset_id)
    assert len(rows) == 4 and len({r["generation"]["questionKey"] for r in rows}) == 4


def test_freezing_the_dataset_mid_run_stops_all_writes(env, owner, worker_conn, settings, s3):
    t, _ = env
    gen = PolicyLLM(owner=owner)

    def freeze(kind, payload):
        if kind == "critic" and gen.count("critic") == 3:
            with tenant_tx(owner, t.ws):
                owner.execute("UPDATE eval_datasets SET frozen_at = now() WHERE workspace_id = %s", (t.ws,))

    gen.hooks.append(freeze)
    enq, job = gen_run(env, owner, worker_conn, settings, s3, gen, params=SINGLE)
    assert job["status"] == "failed" and "frozen" in job["last_error"]
    assert len(cases(owner, t, enq.dataset_id)) == 2


def test_documents_removed_during_generation_are_not_used(env, owner, worker_conn, settings, s3):
    t, _ = env
    gen = PolicyLLM(owner=owner)

    def delete_all(kind, payload):
        if kind == "critic" and gen.count("critic") == 1:
            with tenant_tx(owner, t.ws):
                owner.execute("UPDATE documents SET deleted_at = now() WHERE workspace_id = %s", (t.ws,))

    gen.hooks.append(delete_all)
    enq, job = gen_run(env, owner, worker_conn, settings, s3, gen, params=SINGLE)
    assert cases(owner, t, enq.dataset_id) == []
    assert rejections(owner, t, enq.dataset_id)["source_changed"] >= 1


# ----------------------------------------------------------------------------------------------- isolation and enqueue

def test_tenants_are_isolated(seed, settings, s3, owner, worker_conn):
    a, _ = make_tenant(seed, settings, s3, prefix="alpha")
    b, _ = make_tenant(seed, settings, s3, prefix="zeta")
    gen = PolicyLLM(owner=owner)
    enq, _ = run_generation(owner, worker_conn, settings, s3, a, gen)
    assert gen.texts_seen and not any("zeta" in text for text in gen.texts_seen)  # tenant B's text never reached the model
    for table in ("eval_datasets", "eval_cases", "eval_case_evidence", "testgen_attempts", "llm_calls"):
        with tenant_tx(owner, b.ws):
            assert owner.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"] == 0, table
        with tenant_tx(owner, a.ws):
            assert owner.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"] > 0, table
    with tenant_tx(owner, a.ws):
        docs = {r["document_id"] for r in owner.execute("SELECT document_id FROM eval_case_evidence").fetchall()}
        mine = {r["id"] for r in owner.execute("SELECT id FROM documents").fetchall()}
    assert docs <= mine
    other = connect(get_env("DATABASE_URL_WORKER"))
    try:  # no tenant context at all: forced RLS shows nothing, even to the worker role
        assert other.execute("SELECT count(*) AS n FROM testgen_attempts").fetchone()["n"] == 0
        assert other.execute("SELECT count(*) AS n FROM eval_cases").fetchone()["n"] == 0
    finally:
        other.close()


def _raw_job(owner, ws, payload):
    with tenant_tx(owner, ws):
        return owner.execute("INSERT INTO jobs (workspace_id, type, payload, dedupe_key) VALUES (%s, 'generate_testset', %s, %s) RETURNING id", (ws, Jsonb(payload), f"x:{uuid.uuid4()}")).fetchone()["id"]


def _run_raw(owner, settings, s3, tenant, gen):
    from evalrag_ai.providers.embeddings import HashingEmbeddings
    from evalrag_ai.testgen.handler import TestgenModels
    from evalrag_ai.worker.handlers.ingest_document import Deps
    from evalrag_ai.worker.main import run_worker

    st = settings.model_copy(update={"embedding_provider": PROVIDER, "embedding_model": MODEL})
    run_worker(st, Deps(st, s3, HashingEmbeddings(MODEL), testgen=TestgenModels(gen, gen, tg_settings())), once=True, worker_id="w-raw", workspace_ids=[tenant.ws])


def insert_golden(conn, ws, user, name):
    """Day 15: a golden dataset is complete, frozen and fully provenanced (migration 0004), so the fixture builds a valid one-case golden."""
    src = conn.execute("INSERT INTO eval_datasets (workspace_id, name, kind, created_by) VALUES (%s, %s, 'synthetic', %s) RETURNING id", (ws, f"{name}-src", user)).fetchone()["id"]
    gid = conn.execute(
        "INSERT INTO eval_datasets (workspace_id, name, kind, created_by, frozen_by, lineage, version, source_dataset_id, freeze_manifest, snapshot_sha256) "
        "VALUES (%s, %s, 'golden', %s, %s, %s, 1, %s, '{\"caseCount\": 1}'::jsonb, %s) RETURNING id",
        (ws, name, user, user, f"{name}-lineage", src, "0" * 64)).fetchone()["id"]
    conn.execute(
        "INSERT INTO eval_cases (workspace_id, dataset_id, case_type, question, reference_answer, review_status, reviewed_by, reviewed_at, review_checklist, source_case_id) "
        "VALUES (%s, %s, 'single_hop', 'A golden question?', 'a', 'approved', %s, now(), '{\"questionClear\": true}'::jsonb, gen_random_uuid())", (ws, gid, user))
    conn.execute("UPDATE eval_datasets SET frozen_at = now() WHERE id = %s", (gid,))
    return gid


def test_jobs_naming_another_tenants_dataset_or_recipe_or_a_golden_dataset_fail(seed, settings, s3, owner, worker_conn):
    a, _ = make_tenant(seed, settings, s3, prefix="alpha", docs=3)
    b, _ = make_tenant(seed, settings, s3, prefix="zeta", docs=3)
    with tenant_tx(owner, b.ws):
        b_ds = owner.execute("INSERT INTO eval_datasets (workspace_id, name, kind, created_by) VALUES (%s, 'b', 'synthetic', %s) RETURNING id", (b.ws, b.user)).fetchone()["id"]
    with tenant_tx(owner, a.ws):
        golden = insert_golden(owner, a.ws, a.user, 'g')
        mine = owner.execute("INSERT INTO eval_datasets (workspace_id, name, kind, created_by) VALUES (%s, 'm', 'synthetic', %s) RETURNING id", (a.ws, a.user)).fetchone()["id"]
    gen = PolicyLLM(owner=owner)
    base = {"workspaceId": str(a.ws), "minPassageChars": 100}
    bad = {
        "other_dataset": {**base, "datasetId": str(b_ds), "indexConfigId": str(a.cfg)},
        "other_recipe": {**base, "datasetId": str(mine), "indexConfigId": str(b.cfg)},
        "golden": {**base, "datasetId": str(golden), "indexConfigId": str(a.cfg)},
        "other_workspace_claim": {"workspaceId": str(b.ws), "datasetId": str(mine), "indexConfigId": str(a.cfg)},
        "unknown_field": {**base, "datasetId": str(mine), "indexConfigId": str(a.cfg), "evil": 1},
    }
    ids = {k: _raw_job(owner, a.ws, p) for k, p in bad.items()}
    _run_raw(owner, settings, s3, a, gen)
    with tenant_tx(owner, a.ws):
        for k, jid in ids.items():
            row = owner.execute("SELECT status FROM jobs WHERE id = %s", (jid,)).fetchone()
            assert row["status"] == "failed", k
        # No job wrote a case anywhere; the only case present is the fixture's own single golden case (untouched).
        assert owner.execute("SELECT count(*) AS n FROM eval_cases WHERE dataset_id <> %s", (golden,)).fetchone()["n"] == 0
        assert owner.execute("SELECT count(*) AS n FROM eval_cases WHERE dataset_id = %s", (golden,)).fetchone()["n"] == 1
    assert gen.requests == []  # no model call was spent on any rejected request


def test_workers_without_generation_models_do_not_claim_generation_jobs(env, owner, worker_conn, settings, s3):
    t, _ = env
    enq = enqueue_generate_testset(worker_conn, t.ws, t.user, "ds", {"indexConfigId": str(t.cfg)})
    from evalrag_ai.providers.embeddings import HashingEmbeddings
    from evalrag_ai.worker.handlers.ingest_document import Deps
    from evalrag_ai.worker.main import run_worker

    st = settings.model_copy(update={"embedding_provider": PROVIDER, "embedding_model": MODEL})
    assert run_worker(st, Deps(st, s3, HashingEmbeddings(MODEL)), once=True, worker_id="w-plain", workspace_ids=[t.ws]) == 0
    with tenant_tx(owner, t.ws):
        assert owner.execute("SELECT status FROM jobs WHERE id = %s", (enq.job_id,)).fetchone()["status"] == "queued"


def test_enqueue_is_idempotent_and_validates_before_creating_a_job(env, owner, worker_conn):
    t, _ = env
    p = {"indexConfigId": str(t.cfg), "target": 10}
    first = enqueue_generate_testset(worker_conn, t.ws, t.user, "ds1", p)
    again = enqueue_generate_testset(worker_conn, t.ws, t.user, "ds1", p)
    assert first.created_job and not again.created_job and first.job_id == again.job_id and again.dataset_id == first.dataset_id
    with tenant_tx(owner, t.ws):
        n_jobs = owner.execute("SELECT count(*) AS n FROM jobs WHERE workspace_id = %s", (t.ws,)).fetchone()["n"]
    for name, params, exc in [
        ("ds2", {"indexConfigId": str(t.cfg), "target": 0}, TestgenPayloadError),
        ("ds2", {"indexConfigId": str(t.cfg), "mix": {"single_hop": 1, "multi_hop": 1, "unanswerable": 0}}, TestgenPayloadError),
        ("ds2", {"indexConfigId": str(uuid.uuid4())}, TestgenPayloadError),
        ("ds2", {"target": 5}, TestgenPayloadError),
        ("", {"indexConfigId": str(t.cfg)}, TestgenPayloadError),
    ]:
        with pytest.raises(exc):
            enqueue_generate_testset(worker_conn, t.ws, t.user, name, params)
    with tenant_tx(owner, t.ws):
        assert owner.execute("SELECT count(*) AS n FROM jobs WHERE workspace_id = %s", (t.ws,)).fetchone()["n"] == n_jobs


def test_enqueue_refuses_non_members_viewers_and_frozen_or_golden_datasets(env, owner, worker_conn, seed):
    t, _ = env
    outsider = owner.execute("INSERT INTO users (email, password_hash, display_name) VALUES (%s, 'x', 'O') RETURNING id", (f"o-{uuid.uuid4().hex[:8]}@x.test",)).fetchone()["id"]
    try:
        with pytest.raises(TestgenPayloadError):
            enqueue_generate_testset(worker_conn, t.ws, outsider, "ds", {"indexConfigId": str(t.cfg)})
        owner.execute("INSERT INTO workspace_members (workspace_id, user_id, role) VALUES (%s, %s, 'viewer')", (t.ws, outsider))
        with pytest.raises(TestgenPayloadError):
            enqueue_generate_testset(worker_conn, t.ws, outsider, "ds", {"indexConfigId": str(t.cfg)})
        with tenant_tx(owner, t.ws):
            insert_golden(owner, t.ws, t.user, 'gold')
            owner.execute("INSERT INTO eval_datasets (workspace_id, name, kind, created_by, frozen_at) VALUES (%s, 'frz', 'synthetic', %s, now())", (t.ws, t.user))
        for name in ("gold", "frz"):
            with pytest.raises(DatasetUnavailable):
                enqueue_generate_testset(worker_conn, t.ws, t.user, name, {"indexConfigId": str(t.cfg)})
    finally:  # also when a broken safeguard let the outsider create things: remove whatever references the user first
        owner.execute("DELETE FROM jobs WHERE payload ->> 'requestedBy' = %s", (str(outsider),))
        with tenant_tx(owner, t.ws):
            owner.execute("DELETE FROM eval_datasets WHERE created_by = %s", (outsider,))
        owner.execute("DELETE FROM workspace_members WHERE user_id = %s", (outsider,))
        owner.execute("DELETE FROM users WHERE id = %s", (outsider,))


# ----------------------------------------------------------------------------------------------- the single write transaction

def _running_job(owner, t, worker="w1"):
    with tenant_tx(owner, t.ws):
        return owner.execute(
            "INSERT INTO jobs (workspace_id, type, status, locked_by, locked_at, heartbeat_at, payload) VALUES (%s, 'generate_testset', 'running', %s, now(), now(), '{}') RETURNING id",
            (t.ws, worker),
        ).fetchone()["id"]


def test_unfinished_reservation_survives_worker_handoff(env, owner, worker_conn):
    import time
    from evalrag_ai.ingestion.errors import OwnershipLost
    from evalrag_ai.testgen.errors import BudgetExceeded
    from evalrag_ai.testgen.llmcall import Ledger

    t, _ = env
    job = _running_job(owner, t)
    llm = PolicyLLM()
    old = Ledger(worker_conn, t.ws, job, 1, time.monotonic() + 60, worker_id="w1")
    old.reserve("testgen", llm)  # simulate death after reserve and before usage is returned
    with tenant_tx(owner, t.ws):
        owner.execute("UPDATE jobs SET locked_by = 'w2' WHERE id = %s", (job,))
    with pytest.raises(OwnershipLost):
        old.reserve("testgen", llm)
    new = Ledger(worker_conn, t.ws, job, 1, time.monotonic() + 60, worker_id="w2")
    assert new.calls == 1
    with pytest.raises(BudgetExceeded):
        new.reserve("testgen", llm)


@pytest.mark.parametrize("change", ["stolen", "frozen"])
def test_rejected_attempt_cannot_be_persisted_after_ownership_loss_or_freeze(env, owner, worker_conn, change):
    from evalrag_ai.ingestion.errors import OwnershipLost

    t, _ = env
    with tenant_tx(owner, t.ws):
        ds = owner.execute("INSERT INTO eval_datasets (workspace_id, name, kind, created_by) VALUES (%s, 'd', 'synthetic', %s) RETURNING id", (t.ws, t.user)).fetchone()["id"]
    job = _running_job(owner, t)
    with tenant_tx(owner, t.ws):
        if change == "stolen":
            owner.execute("UPDATE jobs SET locked_by = 'w2' WHERE id = %s", (job,))
        else:
            owner.execute("UPDATE eval_datasets SET frozen_at = now() WHERE id = %s", (ds,))
    with pytest.raises(OwnershipLost if change == "stolen" else DatasetUnavailable):
        store.persist_attempt(worker_conn, t.ws, ds, job, uuid.uuid4().hex * 2, "single_hop", "llm_bad_response", worker_id="w1")
    with tenant_tx(owner, t.ws):
        assert owner.execute("SELECT count(*) AS n FROM testgen_attempts WHERE dataset_id = %s", (ds,)).fetchone()["n"] == 0


def _persist_args(owner, worker_conn, t, dataset_id, job_id, **over):
    docs = store.documents_for_recipe(worker_conn, t.ws, t.cfg)
    anchor = next(iter(docs))
    args = dict(
        ws=t.ws, dataset_id=dataset_id, job_id=job_id, worker_id="w1", case_id=uuid.uuid4(), key=uuid.uuid4().hex + uuid.uuid4().hex, case_type="unanswerable",
        question="Which budget was approved?", answer=None, spans=[], docs=docs, quota=5, doc_cap=5, anchor_doc=anchor,
        generation={"questionKey": uuid.uuid4().hex},
    )
    args.update(over)
    return args


def test_persist_enforces_quota_document_cap_duplicates_and_ownership(env, owner, worker_conn):
    t, _ = env
    with tenant_tx(owner, t.ws):
        ds = owner.execute("INSERT INTO eval_datasets (workspace_id, name, kind, created_by) VALUES (%s, 'd', 'synthetic', %s) RETURNING id", (t.ws, t.user)).fetchone()["id"]
    job = _running_job(owner, t)
    from evalrag_ai.ingestion.errors import OwnershipLost

    store.persist_case(worker_conn, **_persist_args(owner, worker_conn, t, ds, job, generation={"questionKey": "k1", "anchorDocumentId": None}))
    with pytest.raises(store.CaseNotPersisted) as e:  # quota of 1 already reached
        store.persist_case(worker_conn, **_persist_args(owner, worker_conn, t, ds, job, quota=1))
    assert e.value.reason == "quota_filled"
    with pytest.raises(store.CaseNotPersisted) as e:
        store.persist_case(worker_conn, **_persist_args(owner, worker_conn, t, ds, job, generation={"questionKey": "k1"}))
    assert e.value.reason == "duplicate_exact"
    args = _persist_args(owner, worker_conn, t, ds, job, generation={"questionKey": "k2", "anchorDocumentId": "x"})
    args["generation"]["anchorDocumentId"] = str(args["anchor_doc"])
    store.persist_case(worker_conn, **args)
    with pytest.raises(store.CaseNotPersisted) as e:  # document cap of 1 for that anchor
        store.persist_case(worker_conn, **_persist_args(owner, worker_conn, t, ds, job, anchor_doc=args["anchor_doc"], doc_cap=1, generation={"questionKey": "k3", "anchorDocumentId": str(args["anchor_doc"])}))
    assert e.value.reason == "document_cap"
    with pytest.raises(OwnershipLost):
        store.persist_case(worker_conn, **_persist_args(owner, worker_conn, t, ds, job, worker_id="not-the-owner", generation={"questionKey": "k4"}))
    with tenant_tx(owner, t.ws):
        assert owner.execute("SELECT count(*) AS n FROM eval_cases WHERE dataset_id = %s", (ds,)).fetchone()["n"] == 2
        assert owner.execute("SELECT count(*) AS n FROM testgen_attempts WHERE dataset_id = %s", (ds,)).fetchone()["n"] == 2


def test_database_itself_rejects_duplicate_questions_in_a_dataset(env, owner):
    import psycopg

    t, _ = env
    with tenant_tx(owner, t.ws):
        ds = owner.execute("INSERT INTO eval_datasets (workspace_id, name, kind, created_by) VALUES (%s, 'd', 'synthetic', %s) RETURNING id", (t.ws, t.user)).fetchone()["id"]
        for _ in range(1):
            owner.execute("INSERT INTO eval_cases (workspace_id, dataset_id, case_type, question, generation) VALUES (%s, %s, 'unanswerable', 'q', %s)", (t.ws, ds, Jsonb({"questionKey": "same"})))
    with pytest.raises(psycopg.errors.UniqueViolation):
        with tenant_tx(owner, t.ws):
            owner.execute("INSERT INTO eval_cases (workspace_id, dataset_id, case_type, question, generation) VALUES (%s, %s, 'unanswerable', 'q2', %s)", (t.ws, ds, Jsonb({"questionKey": "same"})))
