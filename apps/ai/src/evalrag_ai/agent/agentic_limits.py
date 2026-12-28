"""Exact, cumulative budgets for the agentic answer flow."""

from __future__ import annotations

import re
import unicodedata

from dataclasses import dataclass

from evalrag_ai.retrieval.errors import InvalidQuery


MAX_HISTORY_TURNS = 6
MAX_HISTORY_CHARS = 1000
HISTORY_ROLES = frozenset({"user", "assistant"})


def _int(value, name, low, high):
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not low <= value <= high
    ):
        raise InvalidQuery(f"Invalid {name}.")


@dataclass(frozen=True, slots=True)
class AgenticLimits:
    """Per-run ceilings. Every counter is cumulative across rounds."""

    # Retries after the first retrieval round (blueprint default: 2).
    max_retrieval_retries: int = 2

    # Relevant passages required to proceed to generation.
    min_relevant: int = 1

    # Queries per retrieval round / unique queries per run.
    max_queries_per_round: int = 4
    max_unique_queries: int = 8

    # Candidates sent to one grading call / across the whole run.
    grade_pool: int = 10
    max_grade_candidates: int = 20

    # Grader context: per passage and per call.
    max_grade_passage_chars: int = 1500
    max_grade_context_chars: int = 12_000

    # Logical provider invocations for the whole run, including
    # repair attempts and the one generation call (always reserved).
    max_llm_calls: int = 12
    max_repairs: int = 3

    # Output caps per utility purpose.
    classify_max_tokens: int = 64
    rewrite_max_tokens: int = 512
    grade_max_tokens: int = 512

    def __post_init__(self) -> None:
        _int(self.max_retrieval_retries, "retry limit", 0, 3)
        _int(self.min_relevant, "minimum relevant", 1, 20)
        _int(self.max_queries_per_round, "queries per round", 1, 6)
        _int(self.max_unique_queries, "unique query limit", 1, 16)
        _int(self.grade_pool, "grading pool", 1, 20)
        _int(self.max_grade_candidates, "grading candidate limit", 1, 60)
        _int(self.max_grade_passage_chars, "grading passage size", 200, 4000)
        _int(self.max_grade_context_chars, "grading context size", 1000, 40_000)
        _int(self.max_llm_calls, "LLM call limit", 3, 32)
        _int(self.max_repairs, "repair limit", 0, 8)
        _int(self.classify_max_tokens, "classify token limit", 16, 1024)
        _int(self.rewrite_max_tokens, "rewrite token limit", 16, 2048)
        _int(self.grade_max_tokens, "grade token limit", 16, 2048)

        if self.min_relevant > self.grade_pool:
            raise InvalidQuery("Invalid minimum relevant.")

    def as_config(self) -> dict:
        return {
            name: getattr(self, name)
            for name in self.__slots__
        }


class BudgetExhausted(Exception):
    """A cumulative budget would be exceeded."""


class Budget:
    """Mutable counters for one run."""

    def __init__(self, limits: AgenticLimits) -> None:
        self.limits = limits
        self.rounds = 0
        self.llm_calls = 0
        self.repairs = 0
        self.graded = 0
        self.queries: set[str] = set()

    @property
    def retries_used(self) -> int:
        return max(0, self.rounds - 1)

    def calls_left_for_utility(self) -> int:
        """Calls available to utility nodes; generation is reserved."""

        return max(
            0, self.limits.max_llm_calls - 1 - self.llm_calls
        )

    def reserve_call(self, *, repair: bool = False) -> None:
        if self.calls_left_for_utility() < 1:
            raise BudgetExhausted()

        if repair:
            if self.repairs >= self.limits.max_repairs:
                raise BudgetExhausted()

            self.repairs += 1

        self.llm_calls += 1

    def queries_left(self) -> int:
        return max(
            0, self.limits.max_unique_queries - len(self.queries)
        )

    def grade_candidates_left(self) -> int:
        return max(0, self.limits.max_grade_candidates - self.graded)

    def can_retry(self) -> bool:
        """A further round needs a rewrite call, a grade call, the
        reserved generation call, at least one new query and at least
        one gradable candidate."""

        return (
            self.retries_used < self.limits.max_retrieval_retries
            and self.calls_left_for_utility() >= 2
            and self.queries_left() >= 1
            and self.grade_candidates_left() >= 1
        )


_HISTORY_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff]")


def validate_history(history: object) -> tuple[dict, ...]:
    """Strictly validate optional conversation history.

    Only alternating-free `user`/`assistant` turns are accepted. Any
    other role (notably `system`), extra key, oversized turn or control
    character is rejected, never silently repaired. The result is used
    only as quoted data for classify and rewrite and is never stored.
    """

    if history is None:
        return ()

    if (
        not isinstance(history, (list, tuple))
        or len(history) > MAX_HISTORY_TURNS
    ):
        raise InvalidQuery("Invalid conversation history.")

    turns = []

    for turn in history:
        if (
            not isinstance(turn, dict)
            or set(turn) != {"role", "content"}
            or not isinstance(turn["role"], str)
            or turn["role"] not in HISTORY_ROLES
            or not isinstance(turn["content"], str)
            or not turn["content"].strip()
            or len(turn["content"]) > MAX_HISTORY_CHARS
            or _HISTORY_CONTROLS.search(turn["content"])
            or any(
                unicodedata.category(char) in ("Cf", "Cs", "Zl", "Zp")
                for char in turn["content"]
            )
        ):
            raise InvalidQuery("Invalid conversation history.")

        turns.append({
            "role": turn["role"],
            "content": turn["content"],
        })

    return tuple(turns)
