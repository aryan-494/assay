"""Strict parsing of untrusted generator, critic and support-judge JSON, and the approval decisions.

Reuses the narrow JSON grammar of `agent.structured` (one object, no duplicate keys, no non-finite numbers).
Every parser raises StructuredOutputError on anything unexpected: a malformed response can only ever REJECT a candidate.
`decide_*` functions return a rejection reason or None, and approve only on an explicit, complete set of booleans.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from evalrag_ai.agent.structured import StructuredOutputError, parse_strict_json

MAX_QUESTION_CHARS = 500
MAX_ANSWER_CHARS = 1500
MAX_QUOTE_CHARS = 1200
MAX_REASON_CHARS = 200
MAX_EVIDENCE = 4

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u2028\u2029]")  # newline and tab are allowed in answers and quotes


def _fail(category: str):
    raise StructuredOutputError(category)


def _text(value: object, name: str, max_chars: int, *, multiline: bool = True) -> str:
    if not isinstance(value, str) or _CONTROL.search(value) or any(unicodedata.category(c) in ("Cf", "Cs") for c in value):
        _fail(f"{name}_type")
    if not multiline and ("\n" in value or "\t" in value):
        _fail(f"{name}_type")
    out = value.strip()
    if not out or len(out) > max_chars:
        _fail(f"{name}_length")
    return out


def _exact(value: dict, keys: set[str]) -> None:
    if set(value) != keys:
        _fail("fields")


def _bool(value: dict, key: str) -> bool:
    v = value[key]
    if not isinstance(v, bool):
        _fail(f"{key}_type")
    return v


def _reason(value: dict) -> str:
    r = value["reason"]
    if not isinstance(r, str) or _CONTROL.search(r) or len(r) > MAX_REASON_CHARS * 2:
        _fail("reason_type")
    return " ".join(r.split())[:MAX_REASON_CHARS] or "none"


@dataclass(frozen=True, slots=True)
class Quote:
    passage: int
    quote: str


@dataclass(frozen=True, slots=True)
class GeneratedCase:
    question: str
    reference_answer: str
    evidence: tuple[Quote, ...]


def parse_generated(text: object, passages: int) -> GeneratedCase:
    value = parse_strict_json(text)
    _exact(value, {"question", "reference_answer", "evidence"})
    question = _text(value["question"], "question", MAX_QUESTION_CHARS, multiline=False)
    answer = _text(value["reference_answer"], "answer", MAX_ANSWER_CHARS)
    ev = value["evidence"]
    if not isinstance(ev, list) or not 1 <= len(ev) <= MAX_EVIDENCE:
        _fail("evidence")
    quotes: list[Quote] = []
    for item in ev:
        if not isinstance(item, dict):
            _fail("evidence_item")
        _exact(item, {"passage", "quote"})
        n = item["passage"]
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= passages:
            _fail("evidence_passage")
        # Quotes are NOT stripped: they must match the document text exactly.
        q = item["quote"]
        if not isinstance(q, str) or _CONTROL.search(q) or not q.strip() or len(q) > MAX_QUOTE_CHARS or q != q.strip():
            _fail("evidence_quote")
        quotes.append(Quote(n, q))
    return GeneratedCase(question, answer, tuple(quotes))


def parse_generated_question(text: object) -> str:
    value = parse_strict_json(text)
    _exact(value, {"question"})
    return _text(value["question"], "question", MAX_QUESTION_CHARS, multiline=False)


_CRITIC_KEYS = {"answerable", "evidence_sufficient", "ambiguous", "answer_leakage", "trivial", "answer_correct", "single_passage_sufficient", "reason"}


@dataclass(frozen=True, slots=True)
class Critique:
    answerable: bool
    evidence_sufficient: bool
    ambiguous: bool
    answer_leakage: bool
    trivial: bool
    answer_correct: bool
    single_passage_sufficient: bool
    reason: str

    def as_json(self) -> dict:
        return {k: getattr(self, k) for k in _CRITIC_KEYS}


def parse_critique(text: object) -> Critique:
    value = parse_strict_json(text)
    _exact(value, _CRITIC_KEYS)
    return Critique(**{k: (_reason(value) if k == "reason" else _bool(value, k)) for k in sorted(_CRITIC_KEYS)})


def decide_critique(case_type: str, c: Critique) -> str | None:
    """Rejection reason, or None to approve. Every requirement must be positively met."""
    if not c.answerable:
        return "critic_not_answerable"
    if not c.evidence_sufficient:
        return "critic_evidence_insufficient"
    if c.ambiguous:
        return "critic_ambiguous"
    if c.answer_leakage:
        return "critic_answer_leakage"
    if c.trivial:
        return "critic_trivial"
    if not c.answer_correct:
        return "critic_answer_incorrect"
    if case_type == "multi_hop" and c.single_passage_sufficient:
        return "critic_not_multi_hop"
    return None


_UNANS_KEYS = {"on_topic", "answerable", "ambiguous", "trivial", "reason"}


@dataclass(frozen=True, slots=True)
class UnanswerableCritique:
    on_topic: bool
    answerable: bool
    ambiguous: bool
    trivial: bool
    reason: str

    def as_json(self) -> dict:
        return {k: getattr(self, k) for k in _UNANS_KEYS}


def parse_unanswerable_critique(text: object) -> UnanswerableCritique:
    value = parse_strict_json(text)
    _exact(value, _UNANS_KEYS)
    return UnanswerableCritique(**{k: (_reason(value) if k == "reason" else _bool(value, k)) for k in sorted(_UNANS_KEYS)})


def decide_unanswerable_critique(c: UnanswerableCritique) -> str | None:
    if not c.on_topic:
        return "critic_off_topic"
    if c.answerable:
        return "critic_answerable"
    if c.ambiguous:
        return "critic_ambiguous"
    if c.trivial:
        return "critic_trivial"
    return None


@dataclass(frozen=True, slots=True)
class Support:
    sufficient: bool
    supporting: tuple[int, ...]
    reason: str

    def as_json(self) -> dict:
        return {"sufficient": self.sufficient, "supporting": list(self.supporting), "reason": self.reason}


def parse_support(text: object, passages: int) -> Support:
    value = parse_strict_json(text)
    _exact(value, {"sufficient", "supporting", "reason"})
    sufficient = _bool(value, "sufficient")
    sup = value["supporting"]
    if not isinstance(sup, list) or len(sup) > passages:
        _fail("supporting")
    seen: set[int] = set()
    for n in sup:
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= passages or n in seen:
            _fail("supporting")
        seen.add(n)
    if sufficient != bool(sup):  # "sufficient" with no cited passage, or cited passages without sufficiency, is incoherent
        _fail("support_inconsistent")
    return Support(sufficient, tuple(sorted(seen)), _reason(value))
