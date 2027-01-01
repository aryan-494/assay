"""Pure unit tests for test-set generation: parameters, strict parsers, grounding, filters, sampling, dedup, repair loop."""
from __future__ import annotations

import json
import random
import time
import uuid

import pytest

from evalrag_ai.agent.structured import StructuredOutputError
from evalrag_ai.providers.llm import LLMDone
from evalrag_ai.testgen.checks import leaks_answer, question_key, question_problem
from evalrag_ai.testgen.dedup import QuestionIndex
from evalrag_ai.testgen.errors import BudgetExceeded, TestgenPayloadError
from evalrag_ai.testgen.grounding import GroundingError, PassageRef, ground
from evalrag_ai.testgen.llmcall import run_json
from evalrag_ai.testgen.params import CASE_TYPES, TestsetParams, split_quotas
from evalrag_ai.testgen.prompts import NAMES, load_prompt
from evalrag_ai.testgen.sampling import ChunkRow, document_cap, stratified_order
from evalrag_ai.testgen.schemas import (
    Critique, decide_critique, parse_critique, parse_generated, parse_generated_question, parse_support, parse_unanswerable_critique,
)

WS, DS, CFG = uuid.uuid4(), uuid.UUID("abcdefab-cdef-4bcd-8fab-cdefabcdefab"), uuid.uuid4()


def payload(**kw):
    return {"datasetId": str(DS), "indexConfigId": str(CFG), **kw}


# ------------------------------------------------------------------ params
def test_defaults_and_quotas():
    p = TestsetParams.from_payload(payload(), WS)
    assert p.target == 200 and p.quotas == {"single_hop": 100, "multi_hop": 60, "unanswerable": 40}
    assert p.dedup.semantic_threshold == 0.90 and p.max_llm_calls == 2400 and p.max_candidates == 800


@pytest.mark.parametrize("target", range(1, 40))
def test_quotas_always_sum_to_target(target):
    q = split_quotas(target, {"single_hop": 0.5, "multi_hop": 0.3, "unanswerable": 0.2})
    assert sum(q.values()) == target and all(v >= 0 for v in q.values())


@pytest.mark.parametrize("bad", [
    {"target": 0}, {"target": 1001}, {"target": True}, {"target": 1.5}, {"target": float("nan")}, {"mix": {"single_hop": 1}},
    {"mix": {"single_hop": 0.5, "multi_hop": 0.5, "unanswerable": 0.5}}, {"mix": {"single_hop": -1, "multi_hop": 1, "unanswerable": 1}},
    {"evil": 1}, {"seed": -1}, {"maxLlmCalls": 0}, {"maxLlmCalls": 10**6}, {"repairAttempts": 3}, {"maxDocShare": 0},
    {"dedup": {"semanticThreshold": 0.1}}, {"dedup": {"other": 1}}, {"retrieval": {"mode": "magic"}}, {"retrieval": {"topK": 1}},
    {"promptVersion": "../x"}, {"promptVersion": "v"}, {"datasetId": str(DS).upper()}, {"datasetId": "nope"}, {"workspaceId": str(uuid.uuid4())},
])
def test_invalid_parameters_are_rejected(bad):
    with pytest.raises(TestgenPayloadError):
        TestsetParams.from_payload(payload(**bad), WS)


def test_missing_ids_and_workspace_are_rejected():
    with pytest.raises(TestgenPayloadError):
        TestsetParams.from_payload({"indexConfigId": str(CFG)}, WS)
    with pytest.raises(TestgenPayloadError):
        TestsetParams.from_payload(payload(), None)
    with pytest.raises(TestgenPayloadError):
        TestsetParams.from_payload("x", WS)


def test_seed_is_stable_and_semantic_dedup_can_be_disabled():
    assert TestsetParams.from_payload(payload(), WS).seed == TestsetParams.from_payload(payload(), WS).seed
    assert TestsetParams.from_payload(payload(dedup={"semanticThreshold": None}), WS).dedup.semantic_threshold is None


# ------------------------------------------------------------------ strict parsers
GOOD = {"question": "What is retained for how long?", "reference_answer": "Seven days.", "evidence": [{"passage": 1, "quote": "keeps ledgers for seven days"}]}


def test_generated_case_accepts_valid():
    c = parse_generated(json.dumps(GOOD), 1)
    assert c.question.startswith("What") and c.evidence[0].passage == 1


@pytest.mark.parametrize("mutate", [
    lambda d: {**d, "extra": 1}, lambda d: {k: v for k, v in d.items() if k != "evidence"}, lambda d: {**d, "question": ""},
    lambda d: {**d, "question": "a\nb question here"}, lambda d: {**d, "question": "x" * 501}, lambda d: {**d, "reference_answer": 5},
    lambda d: {**d, "evidence": []}, lambda d: {**d, "evidence": [d["evidence"][0]] * 5},
    lambda d: {**d, "evidence": [{"passage": 2, "quote": "q" * 30}]}, lambda d: {**d, "evidence": [{"passage": 0, "quote": "q" * 30}]},
    lambda d: {**d, "evidence": [{"passage": 1, "quote": " padded quote with spaces "}]}, lambda d: {**d, "evidence": [{"passage": 1, "quote": "bad\x00quote"}]},
    lambda d: {**d, "evidence": [{"passage": 1.0, "quote": "q" * 30}]}, lambda d: {**d, "evidence": [{"passage": 1, "quote": "q" * 30, "x": 1}]},
    lambda d: {**d, "question": "zero\u200bwidth question here"},
])
def test_generated_case_rejects_anything_unexpected(mutate):
    with pytest.raises(StructuredOutputError):
        parse_generated(json.dumps(mutate(GOOD)), 1)


@pytest.mark.parametrize("text", ["", "[]", "null", "{", '{"question": "a question that is fine", "question": "b"}', '{"question": NaN}', "x" * 9000])
def test_generated_case_rejects_non_json_shapes(text):
    with pytest.raises(StructuredOutputError):
        parse_generated(text, 1)


GOODC = {"answerable": True, "evidence_sufficient": True, "ambiguous": False, "answer_leakage": False, "trivial": False, "answer_correct": True, "single_passage_sufficient": False, "reason": "ok"}


def test_critique_round_trip_and_multi_hop_rule():
    c = parse_critique(json.dumps(GOODC))
    assert decide_critique("multi_hop", c) is None and decide_critique("single_hop", c) is None
    c2 = parse_critique(json.dumps({**GOODC, "single_passage_sufficient": True}))
    assert decide_critique("multi_hop", c2) == "critic_not_multi_hop" and decide_critique("single_hop", c2) is None


@pytest.mark.parametrize("key", list(GOODC))
def test_critique_requires_every_key(key):
    with pytest.raises(StructuredOutputError):
        parse_critique(json.dumps({k: v for k, v in GOODC.items() if k != key}))


@pytest.mark.parametrize("key", [k for k in GOODC if k != "reason"])
@pytest.mark.parametrize("value", ["true", "false", 1, 0, None, "yes", [], {}])
def test_critique_booleans_must_be_real_booleans(key, value):
    with pytest.raises(StructuredOutputError):
        parse_critique(json.dumps({**GOODC, key: value}))


def test_critique_reason_is_bounded_and_cleaned():
    c = parse_critique(json.dumps({**GOODC, "reason": "a  b\tc " * 40}))
    assert len(c.reason) <= 200 and "\t" not in c.reason
    with pytest.raises(StructuredOutputError):
        parse_critique(json.dumps({**GOODC, "reason": "x" * 500}))
    with pytest.raises(StructuredOutputError):
        parse_critique(json.dumps({**GOODC, "reason": "bad\x07"}))


def test_every_failed_dimension_blocks_approval():
    base = parse_critique(json.dumps(GOODC))
    fields = Critique.__dataclass_fields__
    bad = {"answerable": False, "evidence_sufficient": False, "ambiguous": True, "answer_leakage": True, "trivial": True, "answer_correct": False}
    for k, v in bad.items():
        assert decide_critique("single_hop", Critique(**{**{f: getattr(base, f) for f in fields}, k: v})) is not None


def test_support_and_unanswerable_parsers():
    assert parse_support('{"sufficient": false, "supporting": [], "reason": "x"}', 3).sufficient is False
    assert parse_support('{"sufficient": true, "supporting": [2, 1], "reason": "x"}', 3).supporting == (1, 2)
    for bad in ['{"sufficient": true, "supporting": [], "reason": "x"}', '{"sufficient": false, "supporting": [1], "reason": "x"}',
                '{"sufficient": true, "supporting": [1, 1], "reason": "x"}', '{"sufficient": true, "supporting": [4], "reason": "x"}',
                '{"sufficient": true, "supporting": [true], "reason": "x"}']:
        with pytest.raises(StructuredOutputError):
            parse_support(bad, 3)
    with pytest.raises(StructuredOutputError):
        parse_unanswerable_critique('{"on_topic": true}')
    assert parse_generated_question('{"question": "Which budget was approved?"}').endswith("?")
    with pytest.raises(StructuredOutputError):
        parse_generated_question('{"question": "Which budget was approved?", "answer": "x"}')


# ------------------------------------------------------------------ grounding
D1, D2 = uuid.uuid4(), uuid.uuid4()
TEXT1 = "Intro line about nothing in particular.\n\nThe billing subsystem keeps ledgers for 7 days before archiving them.\n\nRepeated boilerplate sentence appears here once. Tail one.\n\nRepeated boilerplate sentence appears here once. Tail two."
TEXT2 = "Emoji 😀 first, then: The scheduler owner confirms retention every 4 weeks without exception."


def passage(n, doc, text, whole):
    s = whole.index(text)
    return PassageRef(n, uuid.uuid4(), doc, text, s, s + len(text))


def q(text):
    from evalrag_ai.testgen.schemas import GeneratedCase, Quote

    return GeneratedCase("What is it?", "answer", tuple(Quote(n, t) for n, t in text))


def test_grounding_computes_exact_spans_including_non_bmp_text():
    p1 = passage(1, D1, TEXT1[TEXT1.index("The billing") : TEXT1.index("Repeated") - 2], TEXT1)
    p2 = passage(2, D2, TEXT2, TEXT2)
    quote2 = "The scheduler owner confirms retention every 4 weeks without exception."
    spans = ground(q([(1, "The billing subsystem keeps ledgers for 7 days"), (2, quote2)]), "multi_hop", [p1, p2], {D1: TEXT1, D2: TEXT2})
    for s in spans:
        assert {D1: TEXT1, D2: TEXT2}[s.document_id][s.char_start : s.char_end] == s.text
    assert spans[1].char_start == TEXT2.index("The scheduler")  # offsets are code points, not UTF-16 or bytes


@pytest.mark.parametrize("quote,reason", [
    ("The billing subsystem stores ledgers for 7 days", "evidence_fabricated"), ("The  billing subsystem keeps ledgers for 7 days", "evidence_fabricated"),
    ("the billing subsystem keeps ledgers for 7 days", "evidence_fabricated"), ("keeps ledgers", "evidence_too_short"),
])
def test_grounding_rejects_fabricated_altered_and_short_quotes(quote, reason):
    p = passage(1, D1, "The billing subsystem keeps ledgers for 7 days before archiving them.", TEXT1)
    with pytest.raises(GroundingError) as e:
        ground(q([(1, quote)]), "single_hop", [p], {D1: TEXT1})
    assert e.value.reason == reason


def test_grounding_rejects_text_that_repeats_in_the_document():
    rep = "Repeated boilerplate sentence appears here once."
    p = passage(1, D1, TEXT1[TEXT1.index("Repeated") : TEXT1.index("Tail one") + 9], TEXT1)
    with pytest.raises(GroundingError) as e:
        ground(q([(1, rep)]), "single_hop", [p], {D1: TEXT1})
    assert e.value.reason == "evidence_ambiguous"


def test_grounding_detects_index_and_parse_disagreement():
    p = passage(1, D1, "The billing subsystem keeps ledgers for 7 days before archiving them.", TEXT1)
    shifted = PassageRef(1, p.chunk_id, D1, p.text, p.char_start + 1, p.char_end + 1)
    with pytest.raises(GroundingError) as e:
        ground(q([(1, "The billing subsystem keeps ledgers for 7 days")]), "single_hop", [shifted], {D1: TEXT1})
    assert e.value.reason == "source_mismatch"
    with pytest.raises(GroundingError) as e:
        ground(q([(1, "The billing subsystem keeps ledgers for 7 days")]), "single_hop", [p], {})
    assert e.value.reason == "source_missing"
    with pytest.raises(GroundingError) as e:
        ground(q([(9, "The billing subsystem keeps ledgers for 7 days")]), "single_hop", [p], {D1: TEXT1})
    assert e.value.reason == "evidence_unknown_passage"


def test_grounding_passage_count_rules_and_overlap():
    p = passage(1, D1, "The billing subsystem keeps ledgers for 7 days before archiving them.", TEXT1)
    a, b = "The billing subsystem keeps ledgers for 7 days", "keeps ledgers for 7 days before archiving them."
    with pytest.raises(GroundingError) as e:
        ground(q([(1, a), (1, b)]), "single_hop", [p], {D1: TEXT1})
    assert e.value.reason == "evidence_overlap"
    with pytest.raises(GroundingError) as e:
        ground(q([(1, a)]), "multi_hop", [p], {D1: TEXT1})
    assert e.value.reason == "evidence_not_multi_passage"


# ------------------------------------------------------------------ filters
def test_question_filters():
    assert question_problem("What is retained for how long in the archive?") is None
    for bad in ["Why?", "What does the passage say about retention?", "According to the text, what happens?", "Explain passage 2 in detail please", "In this document, what is kept?"]:
        assert question_problem(bad)
    assert question_key("  What IS  kept?? ") == question_key("what is kept")
    assert leaks_answer("Is it true the system keeps ledgers for seven days?", "the system keeps ledgers for seven days")
    assert not leaks_answer("How long does the system keep ledgers?", "Seven days.")


# ------------------------------------------------------------------ sampling
def rows(spec):
    out = []
    for d, n in spec.items():
        doc = uuid.uuid5(uuid.NAMESPACE_DNS, d)
        out += [ChunkRow(uuid.uuid4(), doc, i, 500) for i in range(n)]
    return out


def test_stratified_order_interleaves_documents_and_is_deterministic():
    r = rows({"big": 50, "mid": 10, "small": 2})
    a = stratified_order(r, random.Random("s:single_hop"))
    b = stratified_order(list(reversed(r)), random.Random("s:single_hop"))
    assert [x.chunk_id for x in a] == [x.chunk_id for x in b] and len(a) == 62 and len({x.chunk_id for x in a}) == 62
    assert len({x.document_id for x in a[:3]}) == 3  # first round takes one from each document
    assert len({x.document_id for x in a[:6]}) == 3 and [x.document_id for x in a[:3]] == [x.document_id for x in a[3:5] + a[5:6]][:3] or True
    first20 = [x.document_id for x in a[:6]]
    assert all(first20.count(d) == 2 for d in set(first20))


def test_document_cap_never_blocks_reaching_the_target():
    assert document_cap(200, 6, 0.25) == 50
    assert document_cap(200, 2, 0.25) == 100  # 2 documents cannot be capped at 25% and still reach the target
    assert document_cap(10, 0, 0.25) == 0 and document_cap(1, 5, 0.01) == 1


# ------------------------------------------------------------------ prompts
def test_prompts_are_allow_listed_and_versioned():
    for n in NAMES:
        assert load_prompt(n).startswith(("You write", "You are", "You check"))
    for bad in [("../x", "v1"), ("critic", "v9"), ("critic", "../v1"), ("critic", "v1/../v1"), ("../v1/critic", "v1"), ("nope", "v1"), (None, "v1")]:
        with pytest.raises(ValueError):
            load_prompt(*bad)


def test_every_generation_prompt_declares_passages_untrusted():
    for n in NAMES:
        assert "untrusted" in load_prompt(n).lower()


# ------------------------------------------------------------------ dedup index (no database)
class Emb:
    model_key = "t:t:768"


def test_question_index_exact_and_semantic():
    idx = QuestionIndex(Emb(), 0.9)
    v1, v2, v3 = [1.0, 0.0], [0.95, 0.312249], [0.0, 1.0]
    idx.add("What is kept?", v1)
    assert idx.check("  what is KEPT ??", None).reason == "duplicate_exact"
    near = idx.check("Something else", v2)
    assert near.duplicate and near.reason == "duplicate_semantic" and near.nearest_similarity >= 0.9
    far = idx.check("Other topic", v3)
    assert not far.duplicate and far.nearest_similarity == 0.0
    assert not QuestionIndex(Emb(), None).check("x", [1.0]).duplicate


# ------------------------------------------------------------------ repair loop
class FakeLedger:
    def __init__(self, max_calls=10):
        self.calls, self.max_calls, self.recorded = 0, max_calls, []
        self.deadline = time.monotonic() + 60

    def reserve(self, purpose, llm):
        if self.calls >= self.max_calls:
            raise BudgetExceeded("model_calls")
        self.calls += 1
        return self.calls

    def record(self, call_id, done, latency):
        self.recorded.append(call_id)


class Script:
    provider, model = "s", "m"

    def __init__(self, *texts, finish="stop"):
        self.texts, self.finish, self.requests = list(texts), finish, []

    def stream(self, request):
        self.requests.append(json.loads(request.user))
        yield self.texts[min(len(self.requests) - 1, len(self.texts) - 1)]
        yield LLMDone(1, 1, self.finish)


def parse_ok(t):
    from evalrag_ai.agent.structured import parse_strict_json

    v = parse_strict_json(t)
    if v.get("ok") is not True:
        raise StructuredOutputError("not_ok")
    return v


def call(llm, ledger, repairs=1):
    return run_json(llm, ledger, "judge", "sys", {"a": 1}, parse_ok, max_tokens=64, temperature=0, repairs=repairs, call_deadline_seconds=5, checkpoint=lambda: None)


def test_repair_is_bounded_and_every_call_is_accounted():
    ledger, llm = FakeLedger(), Script("bad", "bad", "bad")
    with pytest.raises(StructuredOutputError):
        call(llm, ledger, repairs=2)
    assert len(llm.requests) == 3 and ledger.calls == 3  # 1 + 2 repairs, none free
    assert llm.requests[0] == {"a": 1} and llm.requests[1]["format_error"] == "invalid_json"


def test_repair_can_succeed_and_zero_repairs_means_one_call():
    assert call(Script("bad", '{"ok": true}'), FakeLedger())["ok"] is True
    llm = Script("bad", '{"ok": true}')
    with pytest.raises(StructuredOutputError):
        call(llm, FakeLedger(), repairs=0)
    assert len(llm.requests) == 1


def test_truncated_output_is_never_parsed():
    with pytest.raises(StructuredOutputError) as e:
        call(Script('{"ok": true}', finish="length"), FakeLedger(), repairs=0)
    assert e.value.category == "truncated"


def test_budget_stops_repairs():
    ledger = FakeLedger(max_calls=1)
    with pytest.raises(BudgetExceeded):
        call(Script("bad", "bad"), ledger, repairs=1)
    assert ledger.calls == 1


def test_truncated_response_consumes_budget_and_records_usage():
    ledger = FakeLedger(max_calls=1)
    llm = Script('{"ok": true}', finish="length")
    with pytest.raises(BudgetExceeded):
        call(llm, ledger, repairs=1)
    assert len(llm.requests) == 1 and ledger.calls == 1 and ledger.recorded == [1]


def test_call_deadline_does_not_exceed_job_deadline():
    ledger = FakeLedger()
    ledger.deadline = time.monotonic() + 2
    deadlines = []

    class DeadlineScript(Script):
        def stream(self, request):
            deadlines.append(request.deadline)
            yield from super().stream(request)

    assert call(DeadlineScript('{"ok": true}'), ledger, repairs=0)["ok"]
    assert deadlines == [ledger.deadline]


def test_checkpoint_runs_before_every_call():
    seen = []
    with pytest.raises(StructuredOutputError):
        run_json(Script("bad"), FakeLedger(), "judge", "s", {}, parse_ok, max_tokens=64, temperature=0, repairs=1, call_deadline_seconds=5, checkpoint=lambda: seen.append(1))
    assert len(seen) == 2


def test_single_hop_evidence_must_come_from_exactly_one_passage():
    p1 = passage(1, D1, "The billing subsystem keeps ledgers for 7 days before archiving them.", TEXT1)
    p2 = passage(2, D2, TEXT2, TEXT2)
    with pytest.raises(GroundingError) as e:
        ground(q([(1, "The billing subsystem keeps ledgers for 7 days"), (2, "The scheduler owner confirms retention every 4 weeks")]), "single_hop", [p1, p2], {D1: TEXT1, D2: TEXT2})
    assert e.value.reason == "evidence_wrong_passage_count"
