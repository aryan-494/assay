"""Semantic answer verification, bounded regeneration, grounding status.

The judge model sees the exact passages shown to the generator and the
draft split into server-defined units. It may only return one fixed
label per unit. The server then applies checks that do not depend on the
judge (citations present, every number appears in a cited passage,
cited passages share vocabulary with the claim) and may override a
"supported" label. A draft is published only if every unit passes.

Passing means: the judge agreed AND the server checks found no
contradiction with the cited text. It is not proof of truth.
"""

from __future__ import annotations

import re
import unicodedata

from dataclasses import dataclass, replace

from evalrag_ai.agent import runs
from evalrag_ai.agent.agentic_limits import BudgetExhausted
from evalrag_ai.agent.context import _encode
from evalrag_ai.agent.evidence import verify_evidence
from evalrag_ai.agent.structured import (
    StructuredOutputError,
    _exact_keys,
    parse_strict_json,
)
from evalrag_ai.retrieval.errors import InvalidQuery


VERDICTS = frozenset({
    "supported",
    "unsupported",
    "contradicted",
    "misleading_citation",
    "non_factual",
})

UNGROUNDED = (
    "I could not produce an answer that is fully supported by your "
    "documents, so I am not publishing one. Try rephrasing the "
    "question or uploading a document that covers it."
)

_MARKER = re.compile(r"\[([0-9]{1,3})\]")
_NUMBER = re.compile(r"[0-9]+(?:[.,][0-9]+)*")
_WORD = re.compile(r"[^\W\d_]{4,}")

_STOP = frozenset((
    "that this with from have were been will would there their which "
    "about also into than then they them your what when where does "
    "such some more most other these those only just very much many "
    "each both should could"
).split())


def _int(value, name, low, high):
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not low <= value <= high
    ):
        raise InvalidQuery(f"Invalid {name}.")


@dataclass(frozen=True, slots=True)
class VerifyLimits:
    # Regenerations after the first draft (hard cap 2).
    max_regenerations: int = 1

    # Units (sentences) the judge may be asked about per draft.
    max_units: int = 24
    max_unit_chars: int = 800

    # Bound on the serialized judge input.
    max_verify_context_chars: int = 48_000

    verify_max_tokens: int = 512

    def __post_init__(self):
        _int(self.max_regenerations, "regeneration limit", 0, 2)
        _int(self.max_units, "unit limit", 1, 40)
        _int(self.max_unit_chars, "unit size", 100, 2000)
        _int(
            self.max_verify_context_chars,
            "verification context size", 4000, 160_000,
        )
        _int(self.verify_max_tokens, "verification token limit", 64, 2048)

    def as_config(self) -> dict:
        return {n: getattr(self, n) for n in self.__slots__}


# ---- units ---------------------------------------------------------

_BULLET = re.compile(r"^\s*(?:[-*\u2022]|[0-9]{1,2}[.)])\s+")


def split_units(text: str) -> list[str]:
    """Deterministic claim units: sentences, one per bullet line.

    A fragment made only of citation markers joins the previous unit.
    """

    units: list[str] = []

    for line in text.splitlines():
        line = _BULLET.sub("", line).strip()

        if not line:
            continue

        for piece in re.split(r"(?<=[.!?])\s+", line):
            piece = piece.strip()

            if not piece:
                continue

            if not _MARKER.sub("", piece).strip(" .!?") and units:
                units[-1] = f"{units[-1]} {piece}"
            else:
                units.append(piece)

    return units


# ---- strict verdict parsing ----------------------------------------

def parse_verification(text: object, units: int) -> tuple[str, ...]:
    """Exactly one verdict per unit id 1..units; nothing else."""

    if (
        isinstance(units, bool)
        or not isinstance(units, int)
        or units < 1
    ):
        raise StructuredOutputError("units")

    value = parse_strict_json(text)
    _exact_keys(value, {"units"})

    items = value["units"]

    if not isinstance(items, list) or len(items) != units:
        raise StructuredOutputError("units")

    seen: dict[int, str] = {}

    for item in items:
        if not isinstance(item, dict):
            raise StructuredOutputError("unit_item")

        _exact_keys(item, {"id", "verdict"})

        ident = item["id"]
        verdict = item["verdict"]

        if (
            isinstance(ident, bool)
            or not isinstance(ident, int)
            or not 1 <= ident <= units
            or ident in seen
            or not isinstance(verdict, str)
            or verdict not in VERDICTS
        ):
            raise StructuredOutputError("unit_item")

        seen[ident] = verdict

    return tuple(seen[i] for i in range(1, units + 1))


# ---- server-side checks --------------------------------------------

def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


# Common English quantities, bounded to 0..99.
_SMALL_NUMBERS = (
    "zero one two three four five six seven eight nine ten eleven "
    "twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
).split()

_QUANTITY_WORDS = {
    word: number for number, word in enumerate(_SMALL_NUMBERS)
}

for number, tens in enumerate(
    ("twenty", "thirty", "forty", "fifty",
     "sixty", "seventy", "eighty", "ninety"),
    2,
):
    _QUANTITY_WORDS[tens] = number * 10

    for ones in range(1, 10):
        for separator in (" ", "-"):
            _QUANTITY_WORDS[
                tens + separator + _SMALL_NUMBERS[ones]
            ] = number * 10 + ones

_QUANTITY = re.compile(
    r"\b(?:"
    + "|".join(
        re.escape(word)
        for word in sorted(_QUANTITY_WORDS, key=len, reverse=True)
    )
    + r")(?=[ -]+(?:days?|hours?|minutes?|seconds?|weeks?|months?|"
      r"years?|dollars?|rupees?|items?|percent)\b)"
)


def _numbers(text: str) -> set[str]:
    text = _norm(_MARKER.sub(" ", text))
    result = set()

    for token in _NUMBER.findall(text):
        # Normalize conventional thousands separators only.
        if re.fullmatch(
            r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?", token
        ):
            token = token.replace(",", "")

        result.add(token)

    result.update(
        str(_QUANTITY_WORDS[m.group()])
        for m in _QUANTITY.finditer(text)
    )

    return result


_SAFE_FRAMING = frozenset({
    "here is what i found:",
    "here is a summary:",
    "summary:",
    "answer:",
    "in summary:",
    "key points:",
})


def server_check(unit: str, verdict: str, passages) -> str:
    """Return the final verdict for one unit.

    `passages` maps ordinal -> passage text exactly as shown to the
    generator. A model label is only ever downgraded here, never
    upgraded.
    """

    if verdict not in ("supported", "non_factual"):
        return verdict

    cited = sorted({int(n) for n in _MARKER.findall(unit)})
    body = _MARKER.sub(" ", unit)

    if verdict == "non_factual":
        # Only short, citation-free, number-free framing may skip
        # verification.
        framing = " ".join(_norm(body).split())

        if cited or framing not in _SAFE_FRAMING:
            return "unsupported"

        return "non_factual"

    if not cited or any(n not in passages for n in cited):
        return "unsupported"

    source = " ".join(passages[n] for n in cited)

    if not _numbers(unit) <= _numbers(source):
        return "unsupported"

    words = {
        w for w in _WORD.findall(_norm(body)) if w not in _STOP
    }

    source_words = set(_WORD.findall(_norm(source)))

    if words and not words.intersection(source_words):
        return "misleading_citation"

    return "supported"


def evaluate(units, verdicts, passages):
    """-> (problems [(unit_id, label)], overrides, all_ok)."""

    if not units or len(units) != len(verdicts):
        raise StructuredOutputError("units")

    problems = []
    overrides = 0
    supported = 0

    for index, (unit, verdict) in enumerate(zip(units, verdicts), 1):
        final = server_check(unit, verdict, passages)

        if final != verdict:
            overrides += 1

        if final == "supported":
            supported += 1
        elif final != "non_factual":
            problems.append((index, final))

    if supported == 0 and not problems:
        problems.append((0, "unsupported"))

    return problems, overrides, not problems


# ---- run mixin ----------------------------------------------------

class VerifyMixin:
    """Verification behaviour for AgenticRun (opt-in)."""

    verdict = None  # supported | unsupported | skipped
    feedback: tuple = ()
    _any_generation = False
    _verified_ok = False

    @property
    def verifying(self) -> bool:
        return self.p.verify is not None

    # -- hooks used by the Day 10 generation node --

    @property
    def hold_tokens(self) -> bool:
        # Drafts are never streamed while verification is enabled.
        return self.verifying

    def _system_prompt(self):
        if self.feedback:
            return (
                self.p.system_prompt
                + "\n\n"
                + self.p.utility_prompts["regenerate"]
            )

        return self.p.system_prompt

    def _generation_message(self):
        if not self.feedback:
            return self.context.message

        import json

        body = json.loads(self.context.message)
        body["review"] = {"problems": list(self.feedback)}

        return _encode(body)

    # -- generation attempts --

    def _begin_attempt(self):
        self._attempt_open = True
        self._verified_ok = False
        self._unverifiable = False

        self._previous_generation_ms = self.metrics.get(
            "generation_ms", 0.0
        )
        self.metrics["generation_ms"] = 0.0

        self.done = None
        self.filter = None
        self.metrics["generation_attempted"] = False
        self.metrics.pop("input_tokens", None)
        self.metrics.pop("output_tokens", None)
        self.verdict = None

    def _end_attempt(self):
        if not getattr(self, "_attempt_open", False):
            return

        self._attempt_open = False
        attempted = bool(self.metrics.get("generation_attempted"))

        elapsed = self.metrics.get("generation_ms", 0.0)

        if attempted:
            self._any_generation = True
            done = self.done

            self.calls.append(runs.LLMCallRecord(
                purpose="generate",
                provider=self.p.llm.provider,
                model=self.p.llm.model,
                latency_ms=int(self.metrics.get("generation_ms", 0)),
                input_tokens=done.input_tokens if done else None,
                output_tokens=done.output_tokens if done else None,
            ))

        else:
            # A reservation cancelled before invocation is not a call.
            if self.budget.generation_calls > 1:
                self.budget.regenerations -= 1

            self.budget.generation_calls -= 1

        self.metrics["generation_ms"] = round(
            self._previous_generation_ms + elapsed, 2
        )
        self.metrics["generation_attempted"] = self._any_generation

    @property
    def has_draft(self) -> bool:
        return (
            self.error is None
            and self.preset is None
            and self.done is not None
            and self.filter is not None
        )

    # -- the node --

    def verify(self):
        yield self._step("verify", "start")
        started = self.p.clock()
        data = {"attempt": self.budget.generation_calls}

        try:
            self._check_deadline()
            data.update(self._verify_draft())
        except Exception as exc:
            self.verdict = None
            self._node_failure(exc)

        yield self._step("verify", "end", self._ms(started), data)

    def _verify_draft(self) -> dict:
        flt = self.filter
        text = flt.text

        prose = re.sub(r"\[[0-9]+\]", "", text)

        # Drafts Day 10 already refuses are not verified; finalize
        # applies the Day 10 refusal rules to them unchanged.
        if (
            flt.is_sentinel
            or not text.strip()
            or not any(c.isalnum() for c in prose)
        ):
            self.verdict = "skipped"
            self._step_skipped = True
            return {"verdict": "skipped", "reason": "not_checkable"}

        if not flt.cited and not (flt.invalid or flt.malformed_markers):
            self.verdict = "skipped"
            self._step_skipped = True
            return {"verdict": "skipped", "reason": "uncited"}

        limits = self.p.verify

        if flt.invalid or flt.malformed_markers:
            # The model cited passages that were not supplied, or
            # produced broken markers: a fabricated-citation draft.
            return self._reject(
                [(0, "misleading_citation")],
                units=0, overrides=0, reason="invalid_citations",
            )

        # Evidence may have changed since generation started.
        passages = self.context.passages

        verify_evidence(
            self.p.conn,
            self.ws,
            self.cfg,
            [p.chunk for p in passages],
            top_k=len(passages),
        )

        units = split_units(text)

        if (
            not units
            or len(units) > limits.max_units
            or any(len(u) > limits.max_unit_chars for u in units)
        ):
            self.verdict = "skipped"
            self._unverifiable = True
            self._step_skipped = True
            return {"verdict": "skipped", "reason": "unverifiable"}

        shown = {p.ordinal: p.text for p in passages}

        payload = {
            "question": self.question,
            "passages": [
                {"n": n, "text": shown[n]} for n in sorted(shown)
            ],
            "units": [
                {"id": i, "text": u}
                for i, u in enumerate(units, 1)
            ],
        }

        if len(_encode(payload)) > limits.max_verify_context_chars:
            self.verdict = "skipped"
            self._unverifiable = True
            self._step_skipped = True
            return {"verdict": "skipped", "reason": "unverifiable"}

        verdicts = self._utility(
            "verify",
            payload,
            lambda t: parse_verification(t, len(units)),
            limits.verify_max_tokens,
            llm=self.p.judge_llm,
        )

        self._check_deadline()

        verify_evidence(
            self.p.conn,
            self.ws,
            self.cfg,
            [p.chunk for p in passages],
            top_k=len(passages),
        )

        self._check_deadline()

        problems, overrides, ok = evaluate(units, verdicts, shown)

        if ok:
            self.verdict = "supported"
            self._verified_ok = True
            self.feedback = ()

            return {
                "verdict": "supported",
                "units": len(units),
                "overrides": overrides,
            }

        return self._reject(
            [
                (i, label, units[i - 1][:240] if i else "")
                for i, label in problems
            ],
            units=len(units), overrides=overrides,
        )

    def _reject(self, problems, *, units, overrides, reason=None):
        self.verdict = "unsupported"
        self._verified_ok = False

        self.feedback = tuple(
            {
                "unit": p[0],
                "problem": p[1],
                **({"text": p[2]} if len(p) > 2 and p[2] else {}),
            }
            for p in problems[:8]
        )

        out = {
            "verdict": "unsupported",
            "units": units,
            "problems": len(problems),
            "overrides": overrides,
        }

        if reason:
            out["reason"] = reason

        return out
