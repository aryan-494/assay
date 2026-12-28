"""Verification, regeneration, grounding and step telemetry (PostgreSQL)."""

import json

import pytest
from psycopg import pq

from evalrag_ai.agent import AnswerPipeline, runs
from evalrag_ai.agent.agentic_limits import AgenticLimits
from evalrag_ai.agent.errors import AnswerFailed, RunPersistenceError
from evalrag_ai.agent.verification import UNGROUNDED, VerifyLimits
from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.providers.llm import (
    LLMBlocked,
    LLMDone,
    LLMTimeout,
    LLMUnavailable,
)
from helpers.agent_chat import (
    RoutedChat,
    grade_first,
    label,
    rewrite,
    verdicts,
)
from helpers.agent_retriever import RecordingRetriever
from helpers.hybrid_corpus import corpus  # noqa: F401

pytestmark = pytest.mark.integration

QUESTION = "Why did the payment gateway time out?"
GOOD = "Error E-4417 means the payment gateway timed out [1]."
BAD = (
    "Error E-4417 means the payment gateway timed out [1]. "
    "It also charges a fee of 40 dollars [1]."
)


def script(**extra):
    scripts = {
        "classify": [label("in_scope")],
        "rewrite": [rewrite("payment gateway timeout cause")],
        "grade": [grade_first(1)],
        "generate": [GOOD],
        "verify": [verdicts("supported")],
    }
    scripts.update(extra)
    return scripts


def make(conn, llm, *, regen=1, agentic=None, verify=None, **kw):
    pipe = AnswerPipeline(
        conn,
        RecordingRetriever(conn),
        llm,
        agentic=agentic or AgenticLimits(),
        verify=verify or VerifyLimits(max_regenerations=regen),
        **kw,
    )
    return pipe


def stream(pipe, corpus, **kw):
    return list(pipe.stream(
        corpus.ws, QUESTION, index_config_id=corpus.cfg, **kw
    ))


def final_of(events):
    finals = [e for e in events if e.kind == "final"]
    assert len(finals) == 1
    return finals[0].result


def db(conn, corpus, run_id):
    with tenant_tx(conn, corpus.ws):
        run = conn.execute(
            "SELECT * FROM query_runs WHERE id = %s", (run_id,)
        ).fetchone()
        calls = conn.execute(
            "SELECT * FROM llm_calls WHERE run_id = %s ORDER BY id",
            (run_id,),
        ).fetchall()
        steps = conn.execute(
            "SELECT * FROM run_steps WHERE run_id = %s"
            " ORDER BY step_index",
            (run_id,),
        ).fetchall()

    return run, calls, steps


def run_once(conn, corpus, llm, **kw):
    pipe = make(conn, llm, **kw)
    events = stream(pipe, corpus)
    result = final_of(events)
    return events, result, db(conn, corpus, result.run_id)


def fail_code(pipe, corpus):
    events = stream(pipe, corpus)
    errors = [e for e in events if e.kind == "error"]
    assert len(errors) == 1
    assert not any(e.kind == "final" for e in events)
    return errors[0].code, events


# ---- grounded -----------------------------------------------------

def test_grounded_answer_is_verified_and_published(corpus, worker_conn):
    llm = RoutedChat(**script())
    events, result, (run, calls, steps) = run_once(
        worker_conn, corpus, llm
    )

    assert not result.refused
    assert result.grounded is True
    assert result.regenerations == 0
    assert result.citations
    assert llm.purposes() == [
        "classify", "rewrite", "grade", "generate", "verify",
    ]

    assert run["grounded"] is True
    assert run["regenerations"] == 0
    assert run["status"] == "succeeded"
    assert run["pipeline_config"]["grounded_status"] == "verified"


def test_drafts_are_never_streamed_when_verifying(corpus, worker_conn):
    llm = RoutedChat(**script(generate=[BAD, GOOD], verify=[
        verdicts("supported", "unsupported"), verdicts("supported"),
    ]))
    events, result, _ = run_once(worker_conn, corpus, llm)

    assert not [e for e in events if e.kind == "token"]
    assert result.answer == GOOD
    assert "fee" not in result.answer

    # The published answer is the final event; nothing earlier carries
    # draft text.
    for event in events:
        if event.kind != "final":
            assert "fee" not in (event.text or "")
            assert "fee" not in repr(event.data or "")


def test_verification_off_keeps_day11_streaming(corpus, worker_conn):
    llm = RoutedChat(**script())
    pipe = AnswerPipeline(
        worker_conn, RecordingRetriever(worker_conn), llm,
        agentic=AgenticLimits(),
    )

    events = stream(pipe, corpus)
    result = final_of(events)

    assert [e for e in events if e.kind == "token"]
    assert "verify" not in llm.purposes()
    assert result.grounded is None

    run, calls, _ = db(worker_conn, corpus, result.run_id)
    assert run["grounded"] is None
    assert [c["purpose"] for c in calls][-1] == "generate"


def test_verify_requires_agentic_mode(corpus, worker_conn):
    with pytest.raises(Exception):
        AnswerPipeline(
            worker_conn, RecordingRetriever(worker_conn),
            RoutedChat(), verify=VerifyLimits(),
        )

    with pytest.raises(Exception):
        AnswerPipeline(
            worker_conn, RecordingRetriever(worker_conn),
            RoutedChat(), agentic=AgenticLimits(),
            judge_llm=RoutedChat(),
        )


def test_separate_judge_model_is_used_and_recorded(corpus, worker_conn):
    judge = RoutedChat(verify=[verdicts("supported")])
    judge.model = "judge-v1"
    llm = RoutedChat(**script(verify=[]))

    pipe = make(worker_conn, llm, judge_llm=judge)
    result = final_of(stream(pipe, corpus))

    assert judge.purposes() == ["verify"]
    assert "verify" not in llm.purposes()

    _, calls, _ = db(worker_conn, corpus, result.run_id)
    verify_row = [c for c in calls if c["purpose"] == "verify"][0]
    assert verify_row["model"] == "judge-v1"
    assert [c for c in calls if c["purpose"] == "generate"][0][
        "model"
    ] == "scripted-v1"


# ---- unsupported / contradictory / fabricated ----------------------

def test_partially_unsupported_then_regenerated(corpus, worker_conn):
    llm = RoutedChat(**script(generate=[BAD, GOOD], verify=[
        verdicts("supported", "unsupported"), verdicts("supported"),
    ]))
    _, result, (run, calls, _) = run_once(worker_conn, corpus, llm)

    assert result.grounded is True
    assert result.regenerations == 1
    assert run["regenerations"] == 1
    assert [c["purpose"] for c in calls] == [
        "classify", "rewrite", "grade",
        "generate", "verify", "generate", "verify",
    ]

    first, second = llm.requests_for("generate")
    assert "review" not in json.loads(first.user)
    assert "revision" not in first.system

    review = json.loads(second.user)["review"]["problems"]
    assert review[0]["unit"] == 2
    assert review[0]["problem"] == "unsupported"
    assert "fee of 40" in review[0]["text"]
    assert "revision" in second.system

    # Original question and evidence are preserved for regeneration.
    body = json.loads(second.user)
    assert body["question"] == QUESTION
    assert body["context"]


@pytest.mark.parametrize("bad_label", [
    "unsupported", "contradicted", "misleading_citation",
])
def test_every_negative_verdict_blocks_publication(
    corpus, worker_conn, bad_label
):
    llm = RoutedChat(**script(
        generate=[GOOD, GOOD],
        verify=[verdicts(bad_label), verdicts(bad_label)],
    ))
    _, result, (run, calls, _) = run_once(worker_conn, corpus, llm)

    assert result.refused
    assert result.refusal_reason == "ungrounded"
    assert result.answer == UNGROUNDED
    assert result.grounded is False
    assert result.citations == ()
    assert GOOD not in result.answer

    assert run["grounded"] is False
    assert run["refused"] is True
    assert run["regenerations"] == 1
    assert run["answer"] == UNGROUNDED


def test_regeneration_limit_is_enforced(corpus, worker_conn):
    llm = RoutedChat(**script(
        generate=[BAD] * 5,
        verify=[verdicts("supported", "unsupported")] * 5,
    ))
    _, result, (run, calls, _) = run_once(
        worker_conn, corpus, llm, regen=2
    )

    assert result.refused and result.refusal_reason == "ungrounded"
    assert llm.purposes().count("generate") == 3
    assert llm.purposes().count("verify") == 3
    assert run["regenerations"] == 2


def test_zero_regenerations_refuses_immediately(corpus, worker_conn):
    llm = RoutedChat(**script(
        generate=[BAD] * 3,
        verify=[verdicts("supported", "unsupported")] * 3,
    ))
    _, result, (run, _, _) = run_once(
        worker_conn, corpus, llm, regen=0
    )

    assert result.refused
    assert llm.purposes().count("generate") == 1
    assert run["regenerations"] == 0


def test_fabricated_citation_is_rejected_without_judge(
    corpus, worker_conn
):
    fabricated = "Error E-4417 means the gateway timed out [9]."
    llm = RoutedChat(**script(generate=[fabricated, GOOD]))
    _, result, (run, calls, steps) = run_once(
        worker_conn, corpus, llm
    )

    # Draft 1 never reaches the judge; draft 2 does.
    assert llm.purposes().count("verify") == 1
    assert result.grounded is True
    assert run["regenerations"] == 1

    verify_steps = [s for s in steps if s["node"] == "verify"]
    assert verify_steps[0]["output"]["reason"] == "invalid_citations"

    review = json.loads(
        llm.requests_for("generate")[1].user
    )["review"]["problems"]
    assert review == [{"unit": 0, "problem": "misleading_citation"}]


def test_judge_approval_cannot_override_a_fabricated_number(
    corpus, worker_conn
):
    invented = "Retry the charge after 99 minutes [1]."
    llm = RoutedChat(**script(
        generate=[invented, invented],
        verify=[verdicts("supported")] * 2,
    ))
    _, result, (run, _, steps) = run_once(worker_conn, corpus, llm)

    assert result.refused and result.grounded is False

    verify_steps = [s for s in steps if s["node"] == "verify"]
    assert verify_steps[0]["output"]["overrides"] == 1


def test_judge_approval_of_uncited_claim_is_overridden(
    corpus, worker_conn
):
    uncited = (
        "Error E-4417 means the payment gateway timed out [1]. "
        "The vendor was acquired last year."
    )
    llm = RoutedChat(**script(
        generate=[uncited, uncited],
        verify=[verdicts("supported")] * 2,
    ))
    _, result, _ = run_once(worker_conn, corpus, llm)

    assert result.refused and result.refusal_reason == "ungrounded"


# ---- skipped / unverifiable ---------------------------------------

def test_sentinel_is_not_verified_and_keeps_day10_refusal(
    corpus, worker_conn
):
    llm = RoutedChat(**script(generate=["INSUFFICIENT_CONTEXT"]))
    _, result, (run, calls, _) = run_once(worker_conn, corpus, llm)

    assert result.refused
    assert result.refusal_reason == "insufficient_context"
    assert result.grounded is None
    assert "verify" not in llm.purposes()
    assert run["grounded"] is None


def test_uncited_answer_is_not_published(corpus, worker_conn):
    llm = RoutedChat(**script(generate=["The gateway timed out."]))
    _, result, (run, _, _) = run_once(worker_conn, corpus, llm)

    assert result.refused
    assert result.refusal_reason == "uncited_answer"
    assert result.grounded is None
    assert "verify" not in llm.purposes()


def test_too_many_units_is_refused_not_published(corpus, worker_conn):
    llm = RoutedChat(**script(generate=[BAD]))
    _, result, (run, _, _) = run_once(
        worker_conn, corpus, llm,
        verify=VerifyLimits(max_units=1),
    )

    assert result.refused
    assert result.refusal_reason == "unverifiable"
    assert result.grounded is None
    assert "verify" not in llm.purposes()
    assert run["grounded"] is None


# ---- malformed verifier output / provider failures -------------------

@pytest.mark.parametrize("bad", [
    "not json",
    '{"units": [{"id": 1, "verdict": "supported"}], "x": 1}',
    '{"units": []}',
    '{"units": [{"id": 2, "verdict": "supported"}]}',
    '{"units": [{"id": 1, "verdict": "great"}]}',
    '{"units": [{"id": 1, "verdict": "supported"},'
    ' {"id": 1, "verdict": "supported"}]}',
])
def test_malformed_verdict_fails_closed(corpus, worker_conn, bad):
    llm = RoutedChat(**script(verify=[bad, bad]))
    pipe = make(worker_conn, llm)

    code, events = fail_code(pipe, corpus)

    assert code == "llm_bad_response"
    assert llm.purposes().count("verify") == 2  # one repair only
    assert not [e for e in events if e.kind == "token"]

    with tenant_tx(worker_conn, corpus.ws):
        row = worker_conn.execute(
            "SELECT status, answer, grounded, error FROM query_runs"
            " ORDER BY created_at DESC LIMIT 1"
        ).fetchone()

    assert row["status"] == "failed"
    assert row["answer"] is None
    assert row["grounded"] is None


def test_verifier_repair_is_recorded_separately(corpus, worker_conn):
    llm = RoutedChat(**script(verify=["garbage", verdicts("supported")]))
    _, result, (run, calls, _) = run_once(worker_conn, corpus, llm)

    assert result.grounded is True
    log = run["pipeline_config"]["call_log"]
    assert [(c["purpose"], c["repair"]) for c in log][-2:] == [
        ("verify", False), ("verify", True),
    ]
    assert [c["purpose"] for c in calls].count("verify") == 2

    repair_request = json.loads(llm.requests_for("verify")[1].user)
    assert repair_request["format_error"] == "invalid_json"
    assert "garbage" not in llm.requests_for("verify")[1].user


@pytest.mark.parametrize("exc,code", [
    (LLMUnavailable("x"), "llm_unavailable"),
    (LLMTimeout("x"), "llm_timeout"),
])
def test_verifier_provider_failure_never_publishes(
    corpus, worker_conn, exc, code
):
    llm = RoutedChat(**script(verify=[exc]))
    pipe = make(worker_conn, llm)

    got, events = fail_code(pipe, corpus)

    assert got == code
    assert not [e for e in events if e.kind == "token"]


def test_blocked_verifier_refuses(corpus, worker_conn):
    llm = RoutedChat(**script(verify=[LLMBlocked("x")]))
    _, result, (run, _, _) = run_once(worker_conn, corpus, llm)

    assert result.refused
    assert result.refusal_reason == "provider_blocked"
    assert result.grounded is None
    assert GOOD not in result.answer
    assert run["grounded"] is None


def test_failed_regeneration_fails_closed(corpus, worker_conn):
    llm = RoutedChat(**script(
        generate=[BAD, LLMUnavailable("x")],
        verify=[verdicts("supported", "unsupported")],
    ))
    pipe = make(worker_conn, llm)

    code, events = fail_code(pipe, corpus)

    assert code == "llm_unavailable"


# ---- budget --------------------------------------------------------

def test_total_logical_calls_never_exceed_the_budget(
    corpus, worker_conn
):
    llm = RoutedChat(**script(
        generate=[BAD] * 6,
        verify=[verdicts("supported", "unsupported")] * 6,
    ))
    _, result, (run, calls, _) = run_once(
        worker_conn, corpus, llm,
        agentic=AgenticLimits(max_llm_calls=6), regen=2,
    )

    assert len(llm.calls) <= 6
    assert len(calls) == len(llm.calls)
    assert result.refused


def test_minimum_budget_is_exactly_enough_to_verify(corpus, worker_conn):
    llm = RoutedChat(**script())
    _, result, _ = run_once(
        worker_conn, corpus, llm,
        agentic=AgenticLimits(max_llm_calls=5),
    )

    assert result.grounded is True
    assert len(llm.calls) == 5


def test_verification_reserve_is_enforced_for_utility_calls(
    corpus, worker_conn
):
    llm = RoutedChat(**script())
    pipe = make(
        worker_conn, llm, agentic=AgenticLimits(max_llm_calls=4)
    )

    code, _ = fail_code(pipe, corpus)

    assert code == "agent_budget_exhausted"
    assert llm.purposes() == ["classify", "rewrite"]


def test_repair_and_regeneration_share_one_budget(corpus, worker_conn):
    llm = RoutedChat(**script(
        generate=[BAD, GOOD],
        verify=[
            "garbage", verdicts("supported", "unsupported"),
            verdicts("supported"),
        ],
    ))
    _, result, (run, calls, _) = run_once(
        worker_conn, corpus, llm,
        agentic=AgenticLimits(max_llm_calls=8),
    )

    assert result.grounded is True
    assert len(llm.calls) == 8  # 3 utility + 2 gen + 3 verify
    assert result.agent.logical_calls == 8
    assert result.agent.repair_calls == 1
    assert result.agent.generations == 2
    assert result.agent.verifications == 3


def test_regeneration_denied_when_budget_cannot_cover_it(
    corpus, worker_conn
):
    llm = RoutedChat(**script(
        generate=[BAD, GOOD],
        verify=[verdicts("supported", "unsupported"),
                verdicts("supported")],
    ))
    _, result, (run, _, _) = run_once(
        worker_conn, corpus, llm,
        agentic=AgenticLimits(max_llm_calls=5),
    )

    assert result.refused and result.refusal_reason == "ungrounded"
    assert run["regenerations"] == 0
    assert llm.purposes().count("generate") == 1


# ---- evidence changes -------------------------------------------------

def test_evidence_deleted_during_generation_blocks_verification(
    corpus, worker_conn, owner
):
    from test_agentic_pipeline import delete_documents

    llm = RoutedChat(**script(
        on_call=lambda purpose, request: (
            delete_documents(owner, corpus)
            if purpose == "generate" else None
        ),
    ))
    pipe = make(worker_conn, llm)

    code, events = fail_code(pipe, corpus)

    assert code == "evidence_integrity"
    assert "verify" not in llm.purposes()


def test_evidence_modified_during_generation_blocks_verification(
    corpus, worker_conn, owner
):
    def modify(purpose, request):
        if purpose == "generate":
            with tenant_tx(owner, corpus.ws):
                owner.execute(
                    "UPDATE chunks SET content = content || ' edited'"
                    " WHERE workspace_id = %s",
                    (corpus.ws,),
                )

    llm = RoutedChat(**script(on_call=modify))
    pipe = make(worker_conn, llm)

    code, _ = fail_code(pipe, corpus)

    assert code == "evidence_integrity"
    assert "verify" not in llm.purposes()


def test_verifier_sees_exact_passages_and_original_question(
    corpus, worker_conn
):
    llm = RoutedChat(**script())
    run_once(worker_conn, corpus, llm)

    sent = json.loads(llm.requests_for("verify")[0].user)
    shown = json.loads(llm.requests_for("generate")[0].user)

    assert sent["question"] == QUESTION
    assert {p["n"]: p["text"] for p in sent["passages"]} == {
        c["id"]: c["text"] for c in shown["context"]
    }
    assert sent["units"] == [{"id": 1, "text": GOOD}]
    assert llm.requests_for("verify")[0].response_format == "json"
    assert llm.requests_for("verify")[0].temperature == 0.0


# ---- tenant isolation -------------------------------------------------

def test_steps_and_calls_are_tenant_isolated(
    corpus, worker_conn, seed
):
    llm = RoutedChat(**script())
    _, result, (run, calls, steps) = run_once(worker_conn, corpus, llm)

    assert steps
    assert all(s["workspace_id"] == corpus.ws for s in steps)
    assert all(c["workspace_id"] == corpus.ws for c in calls)

    other = seed.tenant()

    with tenant_tx(worker_conn, other.ws):
        count = worker_conn.execute(
            "SELECT count(*) AS n FROM run_steps WHERE run_id = %s",
            (result.run_id,),
        ).fetchone()["n"]

    assert count == 0


def test_record_step_cannot_write_into_another_tenants_run(
    corpus, worker_conn, seed
):
    llm = RoutedChat(**script())
    _, result, _ = run_once(worker_conn, corpus, llm)
    other = seed.tenant()

    written = runs.record_step(
        worker_conn, other.ws, result.run_id,
        index=99, node="verify", status="ok", duration_ms=1,
    )

    assert written is False

    with tenant_tx(worker_conn, corpus.ws):
        assert worker_conn.execute(
            "SELECT count(*) AS n FROM run_steps"
            " WHERE run_id = %s AND step_index = 99",
            (result.run_id,),
        ).fetchone()["n"] == 0


# ---- accounting ---------------------------------------------------------

def test_call_order_and_token_totals_reconcile(corpus, worker_conn):
    llm = RoutedChat(**script(generate=[BAD, GOOD], verify=[
        verdicts("supported", "unsupported"), verdicts("supported"),
    ]))
    _, result, (run, calls, _) = run_once(worker_conn, corpus, llm)

    assert [c["purpose"] for c in calls] == llm.purposes()

    assert run["input_tokens"] == sum(c["input_tokens"] for c in calls)
    assert run["output_tokens"] == sum(c["output_tokens"] for c in calls)
    assert run["input_tokens"] == 7 * 50

    assert all(c["price_known"] is False for c in calls)
    assert all(float(c["cost_usd"]) == 0 for c in calls)


def test_unknown_usage_is_identifiable(corpus, worker_conn):
    unknown = (
        verdicts("supported"),
    )

    def reply(request):
        return verdicts("supported")(request)

    def no_usage(request):
        return (reply(request), LLMDone(None, None, "stop"))

    llm = RoutedChat(**script(verify=[no_usage]))
    _, result, (run, calls, _) = run_once(worker_conn, corpus, llm)

    log = run["pipeline_config"]["call_log"]
    verify = [c for c in log if c["purpose"] == "verify"][0]

    assert verify["input_known"] is False
    assert verify["output_known"] is False
    assert [c for c in log if c["purpose"] == "generate"][0][
        "input_known"
    ] is True

    row = [c for c in calls if c["purpose"] == "verify"][0]
    assert row["input_tokens"] == 0 and row["price_known"] is False


def test_finish_run_guards_grounding_consistency(corpus, worker_conn):
    def start():
        run_id = runs.run_id_for(corpus.ws, None)
        cfg = runs.resolve_index_config(
            worker_conn, corpus.ws, corpus.cfg
        )
        runs.start_run(
            worker_conn, corpus.ws, run_id, cfg, {}, QUESTION
        )
        return run_id

    base = dict(
        status="succeeded", answer="a", error=None, latency_ms=1,
    )

    run_id = start()

    for kwargs in (
        dict(refused=True, grounded=True),
        dict(refused=False, grounded=False),
        dict(refused=False, grounded="yes"),
        dict(refused=False, grounded=None, regenerations=3),
        dict(refused=False, grounded=None, regenerations=-1),
        dict(refused=False, grounded=None, regenerations=True),
    ):
        with pytest.raises(RunPersistenceError):
            runs.finish_run(
                worker_conn, corpus.ws, run_id, **base, **kwargs
            )

    with pytest.raises(RunPersistenceError):
        runs.finish_run(
            worker_conn, corpus.ws, run_id,
            status="failed", answer=None, refused=False,
            error="x_error", latency_ms=1, grounded=True,
        )

    with tenant_tx(worker_conn, corpus.ws):
        status = worker_conn.execute(
            "SELECT status FROM query_runs WHERE id = %s", (run_id,)
        ).fetchone()["status"]

    assert status == "running"  # nothing partial was written

    runs.finish_run(
        worker_conn, corpus.ws, run_id, **base,
        refused=False, grounded=True, regenerations=1,
        calls=[
            runs.LLMCallRecord("generate", "p", "m", 1, 3, 4),
            runs.LLMCallRecord("verify", "p", "m", 1, 5, 6),
            runs.LLMCallRecord("generate", "p", "m", 1, 7, 8),
        ],
    )

    run, calls, _ = db(worker_conn, corpus, run_id)
    assert run["grounded"] is True and run["regenerations"] == 1
    assert [c["purpose"] for c in calls] == [
        "generate", "verify", "generate",
    ]
    assert run["input_tokens"] == 15


def test_legacy_finish_run_call_interface_still_works(
    corpus, worker_conn
):
    run_id = runs.run_id_for(corpus.ws, None)
    cfg = runs.resolve_index_config(worker_conn, corpus.ws, corpus.cfg)
    runs.start_run(worker_conn, corpus.ws, run_id, cfg, {}, QUESTION)

    runs.finish_run(
        worker_conn, corpus.ws, run_id,
        status="succeeded", answer="a", refused=False, error=None,
        latency_ms=1, call=runs.GenerationCall("p", "m", 3, 4, 5),
    )

    run, calls, _ = db(worker_conn, corpus, run_id)
    assert run["grounded"] is None and run["regenerations"] == 0
    assert [c["purpose"] for c in calls] == ["generate"]


def test_persistence_failure_never_publishes_a_verified_answer(
    corpus, worker_conn, monkeypatch
):
    def boom(*a, **k):
        raise RunPersistenceError("x")

    llm = RoutedChat(**script())
    pipe = make(worker_conn, llm)

    monkeypatch.setattr(runs, "finish_run", boom)

    events = stream(pipe, corpus)

    assert [e.code for e in events if e.kind == "error"] == [
        "run_persistence_failed"
    ]
    assert not [e for e in events if e.kind == "final"]
    assert not [e for e in events if e.kind == "token"]


def test_unverified_success_cannot_be_persisted(
    corpus, worker_conn, monkeypatch
):
    """Defence in depth: even if verification were bypassed."""

    from evalrag_ai.agent import verification

    # Pretend the judge approved without setting the flag.
    original = verification.VerifyMixin._verify_draft

    def sloppy(self):
        out = original(self)
        self._verified_ok = False
        return out

    monkeypatch.setattr(
        verification.VerifyMixin, "_verify_draft", sloppy
    )

    llm = RoutedChat(**script())
    pipe = make(worker_conn, llm)
    events = stream(pipe, corpus)

    assert not [e for e in events if e.kind == "final"]
    assert [e.code for e in events if e.kind == "error"] == [
        "run_persistence_failed"
    ]

    with tenant_tx(worker_conn, corpus.ws):
        row = worker_conn.execute(
            "SELECT status, answer FROM query_runs"
            " ORDER BY created_at DESC LIMIT 1"
        ).fetchone()

    assert row["answer"] is None


# ---- no transaction during model calls -----------------------------------

def test_no_transaction_is_open_during_any_model_call(
    corpus, worker_conn
):
    seen = []

    def check(purpose, request):
        seen.append((
            purpose,
            worker_conn.info.transaction_status
            == pq.TransactionStatus.IDLE,
        ))

    llm = RoutedChat(**script(generate=[BAD, GOOD], verify=[
        verdicts("supported", "unsupported"), verdicts("supported"),
    ], on_call=check))
    run_once(worker_conn, corpus, llm)

    assert len(seen) == 7
    assert all(idle for _, idle in seen), seen


# ---- telemetry ---------------------------------------------------------

def test_steps_are_recorded_in_order_without_duplicates(
    corpus, worker_conn
):
    llm = RoutedChat(**script(generate=[BAD, GOOD], verify=[
        verdicts("supported", "unsupported"), verdicts("supported"),
    ]))
    _, result, (run, calls, steps) = run_once(worker_conn, corpus, llm)

    assert [s["step_index"] for s in steps] == list(range(len(steps)))
    assert [s["node"] for s in steps] == [
        "classify", "rewrite", "retrieve", "grade", "evidence",
        "generate", "verify", "evidence", "generate", "verify",
        "finalize",
    ]
    assert all(s["status"] == "ok" for s in steps)
    assert all(s["duration_ms"] is not None for s in steps)

    assert run["pipeline_config"]["agent"]["steps_recorded"] == len(
        steps
    ) - 1  # finalize is written after the summary snapshot
    assert run["pipeline_config"]["agent"]["steps_dropped"] == 0


def test_telemetry_never_contains_content(corpus, worker_conn):
    llm = RoutedChat(**script(generate=[BAD, GOOD], verify=[
        verdicts("supported", "unsupported"), verdicts("supported"),
    ]))
    _, result, (run, calls, steps) = run_once(worker_conn, corpus, llm)

    blob = json.dumps(
        [[s["input"], s["output"]] for s in steps]
    ).lower()

    for forbidden in (
        "payment", "gateway", "timed out", "fee", "40 dollars",
        QUESTION.lower(), "e-4417", "retry the charge",
    ):
        assert forbidden not in blob

    for s in steps:
        for value in (s["output"] or {}).values():
            assert isinstance(value, (bool, int, str))
            assert " " not in str(value)


def test_completed_steps_survive_a_later_failure(corpus, worker_conn):
    llm = RoutedChat(**script(verify=[LLMUnavailable("x")]))
    pipe = make(worker_conn, llm)

    code, _ = fail_code(pipe, corpus)
    assert code == "llm_unavailable"

    with tenant_tx(worker_conn, corpus.ws):
        run = worker_conn.execute(
            "SELECT id, status FROM query_runs"
            " ORDER BY created_at DESC LIMIT 1"
        ).fetchone()

    _, calls, steps = db(worker_conn, corpus, run["id"])

    assert run["status"] == "failed"
    by_node = {s["node"]: s["status"] for s in steps}
    assert [s["node"] for s in steps][:6] == [
        "classify", "rewrite", "retrieve", "grade", "evidence",
        "generate",
    ]
    assert by_node["generate"] == "ok"
    assert by_node["verify"] == "error"
    assert by_node["finalize"] == "error"
    assert [c["purpose"] for c in calls][-2:] == ["generate", "verify"]


def test_skipped_status_is_recorded(corpus, worker_conn):
    llm = RoutedChat(**script(generate=["INSUFFICIENT_CONTEXT"]))
    _, _, (_, _, steps) = run_once(worker_conn, corpus, llm)

    assert {s["node"]: s["status"] for s in steps}["verify"] == "skipped"


def test_record_step_is_idempotent_and_validated(corpus, worker_conn):
    llm = RoutedChat(**script())
    _, result, _ = run_once(worker_conn, corpus, llm)

    args = dict(
        index=50, node="verify", status="ok", duration_ms=3,
        output={"verdict": "supported", "units": 2},
    )

    assert runs.record_step(
        worker_conn, corpus.ws, result.run_id, **args
    ) is True
    assert runs.record_step(
        worker_conn, corpus.ws, result.run_id, **args
    ) is False

    for bad in (
        dict(node="shell"),
        dict(status="done"),
        dict(index=-1),
        dict(index=True),
        dict(index=10_000),
        dict(duration_ms=-1),
        dict(output={"answer": "has spaces in it"}),
        dict(output={"q": "What is the refund policy?"}),
        dict(output={"x": [1]}),
        dict(output={"x": 1.5}),
        dict(output={"Bad Key": 1}),
        dict(output={"x": "a" * 49}),
        dict(output="text"),
    ):
        merged = {**args, "index": 51, **bad}

        with pytest.raises(RunPersistenceError):
            runs.record_step(
                worker_conn, corpus.ws, result.run_id, **merged
            )


def test_telemetry_failure_does_not_fail_the_run(
    corpus, worker_conn, monkeypatch
):
    def boom(*a, **k):
        raise RunPersistenceError("x")

    monkeypatch.setattr(runs, "record_step", boom)

    llm = RoutedChat(**script())
    _, result, (run, _, steps) = run_once(worker_conn, corpus, llm)

    assert result.grounded is True
    assert steps == []
    assert run["pipeline_config"]["agent"]["steps_dropped"] > 0
    assert run["pipeline_config"]["agent"]["steps_recorded"] == 0


def test_record_runs_false_writes_no_telemetry(corpus, worker_conn):
    llm = RoutedChat(**script())
    pipe = make(worker_conn, llm, record_runs=False)
    result = final_of(stream(pipe, corpus))

    with tenant_tx(worker_conn, corpus.ws):
        count = worker_conn.execute(
            "SELECT count(*) AS n FROM run_steps WHERE run_id = %s",
            (result.run_id,),
        ).fetchone()["n"]

    assert count == 0


def test_agentic_without_verify_also_records_steps(corpus, worker_conn):
    llm = RoutedChat(**script())
    pipe = AnswerPipeline(
        worker_conn, RecordingRetriever(worker_conn), llm,
        agentic=AgenticLimits(),
    )
    result = final_of(stream(pipe, corpus))
    _, _, steps = db(worker_conn, corpus, result.run_id)

    assert [s["node"] for s in steps] == [
        "classify", "rewrite", "retrieve", "grade", "evidence",
        "generate", "finalize",
    ]


# ---- cancellation -------------------------------------------------------

def start_and_stop_at(pipe, corpus, node, nth=1):
    events = pipe.stream(
        corpus.ws, QUESTION, index_config_id=corpus.cfg
    )
    seen = 0

    for event in events:
        if (
            event.kind == "step"
            and event.status == "start"
            and event.node == node
        ):
            seen += 1

            if seen == nth:
                events.close()
                return

    raise AssertionError("node never started")


def last_run(conn, corpus):
    with tenant_tx(conn, corpus.ws):
        return conn.execute(
            "SELECT id, status, error, answer, grounded"
            " FROM query_runs ORDER BY created_at DESC LIMIT 1"
        ).fetchone()


def test_cancel_during_verification(corpus, worker_conn):
    llm = RoutedChat(**script())
    pipe = make(worker_conn, llm)

    start_and_stop_at(pipe, corpus, "verify")

    run = last_run(worker_conn, corpus)
    _, calls, steps = db(worker_conn, corpus, run["id"])

    assert (run["status"], run["error"]) == ("failed", "cancelled")
    assert run["answer"] is None and run["grounded"] is None
    assert "verify" not in llm.purposes()
    assert steps[-1]["node"] == "verify"
    assert steps[-1]["status"] == "error"
    assert steps[-1]["output"] == {"interrupted": True}
    assert [s["node"] for s in steps][:-1] == [
        "classify", "rewrite", "retrieve", "grade", "evidence",
        "generate",
    ]
    assert pipe._active.acquire(blocking=False)


def test_cancel_during_regeneration(corpus, worker_conn):
    llm = RoutedChat(**script(generate=[BAD, GOOD], verify=[
        verdicts("supported", "unsupported"), verdicts("supported"),
    ]))
    pipe = make(worker_conn, llm)

    start_and_stop_at(pipe, corpus, "generate", nth=2)

    run = last_run(worker_conn, corpus)
    _, calls, steps = db(worker_conn, corpus, run["id"])

    assert (run["status"], run["error"]) == ("failed", "cancelled")
    assert llm.purposes().count("generate") == 1
    assert run["answer"] is None
    assert steps[-1]["status"] == "error"
    assert [c["purpose"] for c in calls] == llm.purposes()

    persisted, _, _ = db(worker_conn, corpus, run["id"])

    assert persisted["regenerations"] == 0
    assert persisted["input_tokens"] == sum(
        c["input_tokens"] for c in calls
    )


def test_cancel_stops_before_the_judge_is_called(corpus, worker_conn):
    llm = RoutedChat(**script())
    pipe = make(worker_conn, llm)

    events = pipe.stream(
        corpus.ws, QUESTION, index_config_id=corpus.cfg
    )

    for event in events:
        if event.kind == "step" and event.node == "generate" \
                and event.status == "end":
            events.close()
            break

    assert "verify" not in llm.purposes()
    assert last_run(worker_conn, corpus)["error"] == "cancelled"


def test_deadline_during_verification_fails_closed(corpus, worker_conn):
    clock_value = {"t": 0.0}

    def advance(purpose, request):
        if purpose == "verify":
            clock_value["t"] = 1000.0

    llm = RoutedChat(**script(on_call=advance))
    pipe = make(worker_conn, llm, clock=lambda: clock_value["t"])

    code, events = fail_code(pipe, corpus)

    assert code == "llm_timeout"
    assert not [e for e in events if e.kind == "token"]


def test_generation_end_cancellation_retains_accounting(
    corpus, worker_conn
):
    llm = RoutedChat(**script())
    pipe = make(worker_conn, llm)

    events = pipe.stream(
        corpus.ws, QUESTION, index_config_id=corpus.cfg
    )

    for event in events:
        if (
            event.kind == "step"
            and event.node == "generate"
            and event.status == "end"
        ):
            events.close()
            break

    run = last_run(worker_conn, corpus)
    persisted, calls, _ = db(worker_conn, corpus, run["id"])

    assert persisted["status"] == "failed"
    assert persisted["error"] == "cancelled"
    assert [c["purpose"] for c in calls] == llm.purposes()
    assert llm.purposes()[-1] == "generate"
    assert persisted["input_tokens"] == sum(
        c["input_tokens"] for c in calls
    )


def test_verified_mode_preserves_chitchat(corpus, worker_conn):
    llm = RoutedChat(classify=[label("chitchat")])

    events, result, (run, calls, steps) = run_once(
        worker_conn, corpus, llm
    )

    assert result.route == "chitchat"
    assert not result.refused
    assert result.grounded is None
    assert run["grounded"] is None
    assert run["status"] == "succeeded"
    assert [c["purpose"] for c in calls] == ["classify"]
    assert not [e for e in events if e.kind == "token"]
    assert steps[-1]["output"]["outcome"] == "answered"


def test_non_factual_label_cannot_bypass_pipeline_verification(
    corpus, worker_conn
):
    draft = GOOD + " All customers receive unlimited refunds."

    llm = RoutedChat(**script(
        generate=[draft],
        verify=[verdicts("supported", "non_factual")],
    ))

    events, result, _ = run_once(
        worker_conn, corpus, llm, regen=0
    )

    assert result.refused
    assert result.grounded is False
    assert result.refusal_reason == "ungrounded"
    assert not [e for e in events if e.kind == "token"]


def test_evidence_deleted_during_judge_call(corpus, worker_conn, owner):
    from test_agentic_pipeline import delete_documents

    def on_call(purpose, request):
        if purpose == "verify":
            delete_documents(owner, corpus)

    llm = RoutedChat(**script(on_call=on_call))
    pipe = make(worker_conn, llm)
    code, events = fail_code(pipe, corpus)

    assert code == "evidence_integrity"
    assert not [e for e in events if e.kind == "token"]


@pytest.mark.parametrize("record_runs", [True, False])
def test_evidence_rechecked_at_finalization(
    corpus, worker_conn, owner, record_runs
):
    from test_agentic_pipeline import delete_documents

    llm = RoutedChat(**script())
    pipe = make(worker_conn, llm, record_runs=record_runs)

    events = []

    for event in pipe.stream(
        corpus.ws, QUESTION, index_config_id=corpus.cfg
    ):
        events.append(event)

        if (
            event.kind == "step"
            and event.node == "finalize"
            and event.status == "start"
        ):
            delete_documents(owner, corpus)

    assert not [e for e in events if e.kind == "final"]

    assert [e.code for e in events if e.kind == "error"] == [
        "evidence_integrity",
    ]


def test_failed_generation_is_recorded_as_error(
    corpus, worker_conn
):
    llm = RoutedChat(**script(
        generate=[LLMUnavailable("unavailable")],
    ))

    pipe = make(worker_conn, llm)
    code, _ = fail_code(pipe, corpus)

    assert code == "llm_unavailable"

    run = last_run(worker_conn, corpus)
    _, calls, steps = db(worker_conn, corpus, run["id"])

    assert [c["purpose"] for c in calls] == llm.purposes()

    generation = next(s for s in steps if s["node"] == "generate")
    assert generation["status"] == "error"
