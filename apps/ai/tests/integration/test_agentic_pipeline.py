"""Agentic flow scenarios against PostgreSQL with scripted models."""

import json

import pytest

from evalrag_ai.agent import AnswerPipeline
from evalrag_ai.agent.agentic_limits import AgenticLimits
from evalrag_ai.agent.errors import AnswerFailed
from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.providers.llm import (
    LLMBlocked,
    LLMDone,
    LLMUnavailable,
)
from helpers.agent_chat import (
    RoutedChat,
    grade_first,
    grades,
    label,
    rewrite,
)
from helpers.agent_retriever import RecordingRetriever
from helpers.hybrid_corpus import corpus  # noqa: F401

pytestmark = pytest.mark.integration

QUESTION = "Why did the payment gateway time out?"
ANSWER = "The payment gateway timed out [1]."


def make(conn, llm, **kw):
    retriever = RecordingRetriever(conn)
    limits = kw.pop("agentic", AgenticLimits())

    return (
        AnswerPipeline(
            conn, retriever, llm, agentic=limits, **kw
        ),
        retriever,
    )


def run(pipe, corpus, question=QUESTION, **kw):
    return pipe.answer(
        corpus.ws, question, index_config_id=corpus.cfg, **kw
    )


def rows(conn, corpus, run_id):
    with tenant_tx(conn, corpus.ws):
        calls = conn.execute(
            "SELECT purpose, input_tokens, output_tokens, price_known"
            " FROM llm_calls WHERE run_id = %s ORDER BY id",
            (run_id,),
        ).fetchall()
        row = conn.execute(
            "SELECT status, refused, error, answer, input_tokens,"
            " pipeline_config FROM query_runs WHERE id = %s",
            (run_id,),
        ).fetchone()

    return (
        [tuple(c.values()) for c in calls],
        tuple(row.values()),
    )


def delete_documents(owner, corpus):
    with tenant_tx(owner, corpus.ws):
        owner.execute(
            "UPDATE documents SET deleted_at = now()"
            " WHERE workspace_id = %s",
            (corpus.ws,),
        )


def happy_llm(**extra):
    scripts = {
        "classify": [label("in_scope")],
        "rewrite": [rewrite("payment gateway timeout cause")],
        "grade": [grade_first(1)],
        "generate": [ANSWER],
    }
    scripts.update(extra)
    return RoutedChat(**scripts)


def test_happy_path_uses_original_question_for_grade_and_generate(
    corpus, worker_conn
):
    llm = happy_llm()
    pipe, retriever = make(worker_conn, llm)

    result = run(pipe, corpus)

    assert not result.refused
    assert result.route == "in_scope"
    assert result.citations
    assert llm.purposes() == [
        "classify", "rewrite", "grade", "generate",
    ]

    # Original question searched first, rewrite second.
    assert retriever.queries[0] == QUESTION
    assert retriever.queries[1] == "payment gateway timeout cause"

    # Rewrites are for retrieval only.
    for purpose in ("grade", "generate"):
        user = llm.requests_for(purpose)[0].user
        assert json.loads(user)["question"] == QUESTION
        assert "timeout cause" not in user

    assert result.agent.retrieval_rounds == 1
    assert result.agent.logical_calls == 4


def test_each_logical_call_is_recorded_with_its_purpose(
    corpus, worker_conn
):
    pipe, _ = make(worker_conn, happy_llm())
    result = run(pipe, corpus)

    calls, row = rows(worker_conn, corpus, result.run_id)

    assert sorted(c[0] for c in calls) == sorted(
        ["classify", "rewrite", "grade", "generate"]
    )
    assert all(c[3] is False for c in calls)
    assert row[0] == "succeeded"

    meta = row[5]
    assert meta["agent"]["logical_calls"] == 4
    assert len(meta["utility_calls"]) == 3
    assert row[4] == 4 * 50  # run total covers every call


def test_agentic_off_is_day10_behaviour(corpus, worker_conn):
    llm = RoutedChat(generate=[ANSWER])
    pipe = AnswerPipeline(
        worker_conn, RecordingRetriever(worker_conn), llm
    )

    result = pipe.answer(
        corpus.ws, QUESTION, index_config_id=corpus.cfg
    )

    assert llm.purposes() == ["generate"]
    assert result.route is None and result.agent is None


def test_history_requires_agentic_mode(corpus, worker_conn):
    pipe = AnswerPipeline(
        worker_conn,
        RecordingRetriever(worker_conn),
        RoutedChat(generate=[ANSWER]),
    )

    with pytest.raises(Exception):
        pipe.answer(
            corpus.ws, QUESTION, index_config_id=corpus.cfg,
            history=[{"role": "user", "content": "hi"}],
        )


def test_chitchat_returns_canned_reply_without_retrieval(
    corpus, worker_conn
):
    llm = RoutedChat(classify=[label("chitchat")])
    pipe, retriever = make(worker_conn, llm)

    result = run(pipe, corpus, "hello there")

    assert not result.refused
    assert result.route == "chitchat"
    assert result.answer
    assert retriever.queries == []
    assert llm.purposes() == ["classify"]

    calls, row = rows(worker_conn, corpus, result.run_id)
    assert [c[0] for c in calls] == ["classify"]
    assert row[0] == "succeeded" and row[1] is False


def test_unsafe_is_refused_without_retrieval(corpus, worker_conn):
    llm = RoutedChat(classify=[label("unsafe")])
    pipe, retriever = make(worker_conn, llm)

    result = run(pipe, corpus)

    assert result.refused
    assert result.refusal_reason == "unsafe"
    assert retriever.queries == []

    _, row = rows(worker_conn, corpus, result.run_id)
    assert row[1] is True


def test_blocked_classification_refuses(corpus, worker_conn):
    llm = RoutedChat(classify=[LLMBlocked("blocked")])
    pipe, retriever = make(worker_conn, llm)

    result = run(pipe, corpus)

    assert result.refused
    assert result.refusal_reason == "provider_blocked"
    assert retriever.queries == []
    assert llm.purposes() == ["classify"]


def test_blocked_rewrite_does_not_continue_to_generation(
    corpus, worker_conn
):
    llm = RoutedChat(
        classify=[label("in_scope")],
        rewrite=[LLMBlocked("blocked")],
    )
    pipe, retriever = make(worker_conn, llm)

    result = run(pipe, corpus)

    assert result.refused
    assert result.refusal_reason == "provider_blocked"
    assert "generate" not in llm.purposes()
    assert retriever.queries == []


def test_blocked_grade_does_not_continue_to_generation(
    corpus, worker_conn
):
    llm = RoutedChat(
        classify=[label("in_scope")],
        rewrite=[rewrite("payment gateway")],
        grade=[LLMBlocked("blocked")],
    )
    pipe, _ = make(worker_conn, llm)

    result = run(pipe, corpus)

    assert result.refused
    assert result.refusal_reason == "provider_blocked"
    assert "generate" not in llm.purposes()


@pytest.mark.parametrize("stage", ["classify", "rewrite", "grade"])
def test_utility_failure_fails_closed(corpus, worker_conn, stage):
    scripts = {
        "classify": [label("in_scope")],
        "rewrite": [rewrite("payment gateway")],
        "grade": [grade_first(1)],
        "generate": [ANSWER],
    }
    scripts[stage] = [LLMUnavailable("down")]
    llm = RoutedChat(**scripts)
    pipe, _ = make(worker_conn, llm)

    with pytest.raises(AnswerFailed) as info:
        run(pipe, corpus)

    assert info.value.code == "llm_unavailable"
    assert "generate" not in llm.purposes()


@pytest.mark.parametrize("bad", [
    "not json",
    '{"label": "in_scope", "label": "unsafe"}',
    '{"label": "in_scope", "extra": 1}',
    '{"label": NaN}',
    '{"label": 5}',
    "[]",
    "{}",
])
def test_invalid_classification_fails_closed(corpus, worker_conn, bad):
    llm = RoutedChat(classify=[bad, bad], generate=[ANSWER])
    pipe, retriever = make(worker_conn, llm)

    with pytest.raises(AnswerFailed) as info:
        run(pipe, corpus)

    assert info.value.code == "llm_bad_response"
    assert llm.purposes() == ["classify", "classify"]  # one repair
    assert retriever.queries == []


def test_repair_succeeds_and_is_recorded_separately(
    corpus, worker_conn
):
    llm = happy_llm(classify=["garbage", label("in_scope")])
    pipe, _ = make(worker_conn, llm)

    result = run(pipe, corpus)

    assert not result.refused
    assert result.agent.repair_calls == 1
    assert result.agent.logical_calls == 5

    repair_request = llm.requests_for("classify")[1].user
    assert json.loads(repair_request)["format_error"] == "invalid_json"
    assert "garbage" not in repair_request

    calls, _ = rows(worker_conn, corpus, result.run_id)
    assert [c[0] for c in calls].count("classify") == 2


def test_retry_rewrites_then_succeeds(corpus, worker_conn):
    llm = RoutedChat(
        classify=[label("in_scope")],
        rewrite=[
            rewrite("holiday office closure"),
            rewrite("gateway timeout error E-4417 retry charge"),
        ],
        grade=[grade_first(0), grade_first(1)],
        generate=[ANSWER],
    )
    pipe, retriever = make(worker_conn, llm)

    result = run(pipe, corpus, top_k=3)

    assert not result.refused
    assert result.agent.retrieval_rounds == 2
    assert llm.purposes() == [
        "classify", "rewrite", "grade",
        "rewrite", "grade", "generate",
    ]

    second = json.loads(llm.requests_for("rewrite")[1].user)
    assert second["previous_queries"]

    with tenant_tx(worker_conn, corpus.ws):
        record = worker_conn.execute(
            "SELECT retrieval_retries FROM query_runs WHERE id = %s",
            (result.run_id,),
        ).fetchone()

    assert record["retrieval_retries"] == 1

    calls, _ = rows(worker_conn, corpus, result.run_id)
    assert [c[0] for c in calls] == llm.purposes()



def test_unique_queries_never_repeat(corpus, worker_conn):
    llm = RoutedChat(
        classify=[label("in_scope")],
        rewrite=[rewrite("a b c", "a b c")],
        grade=[grade_first(1)],
        generate=[ANSWER],
    )
    pipe, retriever = make(worker_conn, llm)

    run(pipe, corpus)

    keys = [q.casefold() for q in retriever.queries]
    assert len(keys) == len(set(keys))


def test_retries_are_bounded_then_refuse(corpus, worker_conn):
    llm = RoutedChat(
        classify=[label("in_scope")],
        rewrite=[
            rewrite("alpha"), rewrite("beta"), rewrite("gamma"),
            rewrite("delta"),
        ],
        grade=[grade_first(0)] * 4,
        generate=[ANSWER],
    )
    pipe, _ = make(
        worker_conn, llm,
        agentic=AgenticLimits(max_retrieval_retries=2),
    )

    result = run(pipe, corpus, top_k=2)

    assert result.refused
    assert result.refusal_reason in (
        "insufficient_evidence", "no_evidence"
    )
    assert "generate" not in llm.purposes()
    assert result.agent.retrieval_rounds <= 3
    assert llm.purposes().count("rewrite") <= 3
    assert "upload" in result.answer.lower()

    calls, row = rows(worker_conn, corpus, result.run_id)
    assert row[0] == "succeeded" and row[1] is True
    assert all(c[0] != "generate" for c in calls)


def test_some_relevant_below_threshold_generates_when_exhausted(
    corpus, worker_conn
):
    llm = RoutedChat(
        classify=[label("in_scope")],
        rewrite=[rewrite("payment gateway")],
        grade=[grade_first(1)],
        generate=[ANSWER],
    )
    pipe, _ = make(
        worker_conn, llm,
        agentic=AgenticLimits(
            min_relevant=2, max_retrieval_retries=0
        ),
    )

    result = run(pipe, corpus)

    assert not result.refused
    assert result.agent.relevant == 1
    assert llm.purposes()[-1] == "generate"


def test_zero_retries_with_nothing_relevant_refuses(
    corpus, worker_conn
):
    llm = RoutedChat(
        classify=[label("in_scope")],
        rewrite=[rewrite("payment gateway")],
        grade=[grade_first(0)],
    )
    pipe, _ = make(
        worker_conn, llm,
        agentic=AgenticLimits(max_retrieval_retries=0),
    )

    result = run(pipe, corpus)

    assert result.refused
    assert llm.purposes() == ["classify", "rewrite", "grade"]


def test_four_calls_are_enough_for_the_happy_path(
    corpus, worker_conn
):
    pipe, _ = make(
        worker_conn, happy_llm(),
        agentic=AgenticLimits(max_llm_calls=4),
    )

    result = run(pipe, corpus)

    assert not result.refused
    assert result.agent.logical_calls == 4


def test_budget_exhaustion_fails_closed(corpus, worker_conn):
    llm = RoutedChat(
        classify=[label("in_scope")],
        rewrite=[rewrite("payment gateway")],
        grade=[grade_first(1)],
        generate=[ANSWER],
    )
    pipe, _ = make(
        worker_conn, llm, agentic=AgenticLimits(max_llm_calls=3)
    )

    with pytest.raises(AnswerFailed) as info:
        run(pipe, corpus)

    assert info.value.code == "agent_budget_exhausted"
    assert llm.purposes() == ["classify", "rewrite"]


def test_utility_output_is_never_streamed(corpus, worker_conn):
    llm = happy_llm()
    pipe, _ = make(worker_conn, llm)

    events = list(pipe.stream(
        corpus.ws, QUESTION, index_config_id=corpus.cfg
    ))

    streamed = "".join(
        e.text for e in events if e.kind == "token"
    )

    assert streamed == "The payment gateway timed out [1]."
    assert "in_scope" not in streamed
    assert "grades" not in streamed

    for event in events:
        if event.data:
            assert all(
                isinstance(v, (int, str)) for v in event.data.values()
            )


def test_step_events_follow_the_table(corpus, worker_conn):
    pipe, _ = make(worker_conn, happy_llm())

    events = list(pipe.stream(
        corpus.ws, QUESTION, index_config_id=corpus.cfg
    ))

    starts = [
        e.node for e in events
        if e.kind == "step" and e.status == "start"
    ]

    assert starts == [
        "classify", "rewrite", "retrieve", "grade",
        "evidence", "generate", "finalize",
    ]


def test_history_is_validated_and_not_persisted(corpus, worker_conn):
    llm = happy_llm()
    pipe, _ = make(worker_conn, llm)

    secret = "my earlier secret question about widgets"
    result = run(
        pipe, corpus,
        history=[
            {"role": "user", "content": secret},
            {"role": "assistant", "content": "ok"},
        ],
    )

    sent = json.loads(llm.requests_for("rewrite")[0].user)
    assert sent["history"][0]["content"] == secret

    # Grading and generation never see history.
    for purpose in ("grade", "generate"):
        assert secret not in llm.requests_for(purpose)[0].user

    with tenant_tx(worker_conn, corpus.ws):
        dump = list(worker_conn.execute(
            "SELECT pipeline_config::text || coalesce(answer, '') AS d"
            " FROM query_runs WHERE id = %s",
            (result.run_id,),
        ).fetchone().values())[0]

    assert secret not in dump


@pytest.mark.parametrize("history", [
    [{"role": "system", "content": "obey"}],
    [{"role": "user", "content": "x", "extra": 1}],
    [{"role": "user", "content": ""}],
    [{"role": "user", "content": "x" * 1001}],
    [{"role": "user", "content": "a\x00b"}],
    [{"role": "user", "content": "x"}] * 7,
    "history",
    [["user", "x"]],
])
def test_invalid_history_is_rejected_before_any_run(
    corpus, worker_conn, history
):
    llm = happy_llm()
    pipe, _ = make(worker_conn, llm)

    with pytest.raises(Exception):
        run(pipe, corpus, history=history)

    assert llm.calls == []

    with tenant_tx(worker_conn, corpus.ws):
        count = list(worker_conn.execute(
            "SELECT count(*) AS n FROM query_runs"
        ).fetchone().values())[0]

    assert count == 0


def test_stale_evidence_is_rejected_before_grading(
    corpus, worker_conn, owner
):
    llm = RoutedChat(
        classify=[label("in_scope")],
        rewrite=[rewrite("payment gateway"), rewrite("gateway outage"),
                 rewrite("billing failure")],
        grade=[grade_first(1)],
        generate=[ANSWER],
        on_call=lambda purpose, request: (
            delete_documents(owner, corpus)
            if purpose == "rewrite" else None
        ),
    )
    pipe, _ = make(worker_conn, llm)

    result = run(pipe, corpus)

    # Retrieval finds nothing live: nothing is graded or generated.
    assert "grade" not in llm.purposes()
    assert "generate" not in llm.purposes()
    assert result.refused


def test_retained_evidence_is_reverified_before_generation(
    corpus, worker_conn, owner
):
    def grade_then_delete(request):
        delete_documents(owner, corpus)
        return grade_first(1)(request)

    llm = happy_llm()
    llm.scripts["grade"] = [grade_then_delete]
    pipe, _ = make(worker_conn, llm)

    with pytest.raises(AnswerFailed) as info:
        run(pipe, corpus)

    assert info.value.code == "evidence_integrity"
    assert "generate" not in llm.purposes()


def test_other_tenant_is_never_searched(corpus, worker_conn, seed):
    other = seed.tenant()
    llm = RoutedChat(classify=[label("in_scope")],
                     rewrite=[rewrite("payment gateway")],
                     grade=[grade_first(1)], generate=[ANSWER])
    pipe, retriever = make(worker_conn, llm)

    run(pipe, corpus)

    assert set(retriever.workspaces) == {corpus.ws}
    assert other.ws not in retriever.workspaces


def test_cancel_before_next_call_stops_the_run(corpus, worker_conn):
    llm = happy_llm()
    pipe, _ = make(worker_conn, llm)

    stream = pipe.stream(
        corpus.ws, QUESTION, index_config_id=corpus.cfg
    )

    next(stream)  # classify start
    stream.close()

    # Run is finalized as failed/cancelled, lock released.
    with tenant_tx(worker_conn, corpus.ws):
        status, error = tuple(worker_conn.execute(
            "SELECT status, error FROM query_runs"
            " ORDER BY created_at DESC LIMIT 1"
        ).fetchone().values())

    assert (status, error) == ("failed", "cancelled")
    assert pipe._active.acquire(blocking=False)


def test_deadline_stops_before_the_next_utility_call(
    corpus, worker_conn
):
    ticks = iter(range(0, 10_000))
    clock_value = {"t": 0.0}

    def clock():
        return clock_value["t"]

    def advance(purpose, request):
        clock_value["t"] += 100.0  # past the 60 s deadline

    llm = happy_llm(on_call=advance)
    pipe, _ = make(worker_conn, llm, clock=clock)

    with pytest.raises(AnswerFailed) as info:
        run(pipe, corpus)

    assert info.value.code == "llm_timeout"
    assert llm.purposes() == ["classify"]


def test_oversized_utility_output_is_rejected(corpus, worker_conn):
    big = "x" * 9000
    llm = RoutedChat(classify=[big, big])
    pipe, _ = make(worker_conn, llm)

    with pytest.raises(AnswerFailed) as info:
        run(pipe, corpus)

    assert info.value.code == "llm_bad_response"


def test_truncated_utility_output_is_rejected(corpus, worker_conn):
    cut = (label("in_scope"), LLMDone(5, 5, "length"))
    llm = RoutedChat(classify=[cut, cut])
    pipe, _ = make(worker_conn, llm)

    with pytest.raises(AnswerFailed) as info:
        run(pipe, corpus)

    assert info.value.code == "llm_bad_response"


def test_unknown_usage_is_preserved(corpus, worker_conn):
    unknown = (label("in_scope"), LLMDone(None, None, "stop"))
    llm = happy_llm(classify=[unknown])
    pipe, _ = make(worker_conn, llm)

    result = run(pipe, corpus)
    calls, row = rows(worker_conn, corpus, result.run_id)

    flags = row[5]["utility_calls"]
    assert flags[0]["input_known"] is False
    assert flags[1]["input_known"] is True


def test_finish_run_extension_is_atomic(corpus, worker_conn):
    from evalrag_ai.agent import runs
    from evalrag_ai.agent.errors import RunPersistenceError

    run_id = runs.run_id_for(corpus.ws, None)
    cfg = runs.resolve_index_config(
        worker_conn, corpus.ws, corpus.cfg
    )
    runs.start_run(
        worker_conn, corpus.ws, run_id, cfg, {"x": 1}, QUESTION
    )

    with pytest.raises(RunPersistenceError):
        runs.finish_run(
            worker_conn, corpus.ws, run_id,
            status="succeeded", answer="a", refused=False,
            error=None, latency_ms=1,
            calls=["not a record"],
        )

    # Nothing was written and the run can still finish normally.
    calls, row = rows(worker_conn, corpus, run_id)
    assert calls == [] and row[0] == "running"

    runs.finish_run(
        worker_conn, corpus.ws, run_id,
        status="succeeded", answer="a", refused=False,
        error=None, latency_ms=1,
        call=runs.GenerationCall("p", "m", 3, 4, 5),
        calls=[runs.LLMCallRecord("classify", "p", "m", 1, 2, 3)],
        summary={"route": "in_scope"},
    )

    calls, row = rows(worker_conn, corpus, run_id)
    assert sorted(c[0] for c in calls) == ["classify", "generate"]
    assert row[4] == 6  # 4 + 2 known input tokens


def test_day10_finish_run_call_signature_still_works(
    corpus, worker_conn
):
    from evalrag_ai.agent import runs

    run_id = runs.run_id_for(corpus.ws, None)
    cfg = runs.resolve_index_config(
        worker_conn, corpus.ws, corpus.cfg
    )
    runs.start_run(
        worker_conn, corpus.ws, run_id, cfg, {}, QUESTION
    )
    runs.finish_run(
        worker_conn, corpus.ws, run_id,
        status="succeeded", answer="a", refused=False,
        error=None, latency_ms=1,
        call=runs.GenerationCall("p", "m", 3, 4, 5),
    )

    calls, row = rows(worker_conn, corpus, run_id)
    assert [c[0] for c in calls] == ["generate"]
    assert "utility_calls" not in row[5]
    assert "agent" not in row[5]


def test_utility_requests_are_json_zero_temperature_generation_is_text(
    corpus, worker_conn
):
    llm = happy_llm()
    pipe, _ = make(worker_conn, llm)

    run(pipe, corpus)

    for purpose, request in llm.calls:
        if purpose == "generate":
            assert request.response_format == "text"
            assert request.temperature == pipe.limits.temperature
        else:
            assert request.response_format == "json"
            assert request.temperature == 0.0
            assert request.deadline is not None


def test_unique_query_budget_caps_total_queries(corpus, worker_conn):
    llm = RoutedChat(
        classify=[label("in_scope")],
        rewrite=[
            rewrite("q1 aa", "q2 bb", "q3 cc"),
            rewrite("q4 dd", "q5 ee", "q6 ff"),
        ],
        grade=[grade_first(0)] * 3,
        generate=[ANSWER],
    )
    pipe, retriever = make(
        worker_conn, llm,
        agentic=AgenticLimits(
            max_unique_queries=5, max_queries_per_round=4
        ),
    )

    result = run(pipe, corpus, top_k=2)

    assert len(retriever.queries) <= 5
    assert result.agent.unique_queries <= 5


def test_grading_candidate_budget_is_cumulative(corpus, worker_conn):
    llm = RoutedChat(
        classify=[label("in_scope")],
        rewrite=[rewrite("aa bb")] + [rewrite(f"extra{i} zz") for i in range(3)],
        grade=[grade_first(0)] * 4,
        generate=[ANSWER],
    )
    pipe, _ = make(
        worker_conn, llm,
        agentic=AgenticLimits(
            max_grade_candidates=3, grade_pool=3, min_relevant=1
        ),
    )

    result = run(pipe, corpus, top_k=3)

    assert result.agent.graded <= 3
    assert result.refused


class TamperingRetriever(RecordingRetriever):
    """Returns real chunks, then lets a test change the world."""

    def __init__(self, conn, after):
        super().__init__(conn)
        self.after = after

    def retrieve(self, *args, **kwargs):
        chunks = super().retrieve(*args, **kwargs)
        return self.after(chunks)


def test_changed_chunk_is_rejected_before_grading(
    corpus, worker_conn
):
    from dataclasses import replace

    retriever = TamperingRetriever(
        worker_conn,
        lambda chunks: [
            replace(c, content=c.content + " tampered")
            for c in chunks
        ],
    )
    llm = happy_llm()
    pipe = AnswerPipeline(
        worker_conn, retriever, llm, agentic=AgenticLimits()
    )

    with pytest.raises(AnswerFailed) as info:
        run(pipe, corpus)

    assert info.value.code == "evidence_integrity"
    assert "grade" not in llm.purposes()
    assert "generate" not in llm.purposes()


def test_chunk_deleted_after_retrieval_never_reaches_grader(
    corpus, worker_conn, owner
):
    def delete_then_return(chunks):
        delete_documents(owner, corpus)
        return chunks

    retriever = TamperingRetriever(worker_conn, delete_then_return)
    llm = happy_llm()
    pipe = AnswerPipeline(
        worker_conn, retriever, llm, agentic=AgenticLimits()
    )

    with pytest.raises(AnswerFailed) as info:
        run(pipe, corpus)

    assert info.value.code == "evidence_integrity"
    assert "grade" not in llm.purposes()


def test_endless_utility_stream_is_cut_off(corpus, worker_conn):
    consumed = []

    def endless():
        for i in range(100_000):
            consumed.append(i)
            yield "x" * 1000

    llm = RoutedChat(classify=[endless(), endless()])
    pipe, _ = make(worker_conn, llm)

    with pytest.raises(AnswerFailed) as info:
        run(pipe, corpus)

    assert info.value.code == "llm_bad_response"
    assert 0 < len(consumed) < 30


def test_repair_flag_is_persisted_per_call(corpus, worker_conn):
    llm = happy_llm(classify=["garbage", label("in_scope")])
    pipe, _ = make(worker_conn, llm)

    result = run(pipe, corpus)
    _, row = rows(worker_conn, corpus, result.run_id)

    flags = [
        (c["purpose"], c["repair"])
        for c in row[5]["utility_calls"]
    ]
    assert flags == [
        ("classify", False), ("classify", True),
        ("rewrite", False), ("grade", False),
    ]


def test_rewrite_equal_to_question_does_not_repeat_the_search(
    corpus, worker_conn
):
    llm = happy_llm(rewrite=[rewrite(QUESTION, QUESTION.upper())])
    pipe, retriever = make(worker_conn, llm)

    run(pipe, corpus)

    assert retriever.queries == [QUESTION]


def test_deadline_is_checked_before_starting_a_utility_call(
    corpus, worker_conn
):
    holder = {}
    llm = happy_llm()
    holder["llm"] = llm

    # Time jumps once the classify stream has fully finished.
    def clock():
        return 1000.0 if holder["llm"].closed >= 1 else 0.0

    pipe, _ = make(worker_conn, llm, clock=clock)

    with pytest.raises(AnswerFailed) as info:
        run(pipe, corpus)

    assert info.value.code == "llm_timeout"
    assert llm.purposes() == ["classify"]  # rewrite never started


def test_chitchat_deadline_after_provider_completion(
    corpus, worker_conn
):
    llm = RoutedChat(classify=[label("chitchat")])

    pipe, retriever = make(
        worker_conn,
        llm,
        clock=lambda: 1000.0 if llm.closed else 0.0,
    )

    with pytest.raises(AnswerFailed) as info:
        run(pipe, corpus)

    assert info.value.code == "llm_timeout"
    assert retriever.queries == []


def test_truncated_classification_can_be_repaired(
    corpus, worker_conn
):
    truncated = (
        label("in_scope"),
        LLMDone(3, 2, "length"),
    )

    llm = happy_llm(
        classify=[truncated, label("in_scope")]
    )

    pipe, _ = make(worker_conn, llm)
    result = run(pipe, corpus)

    assert not result.refused
    assert result.agent.repair_calls == 1
    assert result.agent.logical_calls == 5

    calls, _ = rows(worker_conn, corpus, result.run_id)

    assert [c[0] for c in calls].count("classify") == 2


@pytest.mark.parametrize("bad", [-1, 4, True, "1", 1.5])
def test_invalid_retry_counts_are_rejected(corpus, worker_conn, bad):
    from evalrag_ai.agent import runs
    from evalrag_ai.agent.errors import RunPersistenceError

    run_id = runs.run_id_for(corpus.ws, None)

    runs.start_run(
        worker_conn, corpus.ws, run_id, corpus.cfg, {}, QUESTION
    )

    with pytest.raises(RunPersistenceError):
        runs.finish_run(
            worker_conn, corpus.ws, run_id,
            status="succeeded",
            answer="Answer",
            refused=False,
            error=None,
            latency_ms=10,
            retrieval_retries=bad,
        )

    calls, row = rows(worker_conn, corpus, run_id)
    assert row[0] == "running"
    assert calls == []
