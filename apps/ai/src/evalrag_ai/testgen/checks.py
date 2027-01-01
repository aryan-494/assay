"""Cheap deterministic filters that run before any critic call (so a model call is never spent on an obvious reject)."""
from __future__ import annotations

import re

from evalrag_ai.agent.structured import normalize_query

MIN_QUESTION_CHARS = 12
_CONTEXT_REFS = re.compile(
    r"\b(the|this|that|above|following|given)\s+(passage|text|excerpt|document|section|paragraph|context|snippet|chunk)\b"
    r"|\bpassage\s*\d+\b|\baccording to (the|this) (author|text|document)\b",
    re.IGNORECASE,
)
_WORDS = re.compile(r"[^\W_]+", re.UNICODE)


def question_key(question: str) -> str:
    """Normalized key for exact de-duplication (NFKC, case-folded, whitespace and edge punctuation removed)."""
    return normalize_query(question)


def question_problem(question: str) -> str | None:
    if len(question.strip()) < MIN_QUESTION_CHARS or len(_WORDS.findall(question)) < 3:
        return "question_too_short"
    if _CONTEXT_REFS.search(question):
        return "question_context_dependent"
    return None


def leaks_answer(question: str, answer: str) -> bool:
    """True when the reference answer (or its core) already appears in the question."""
    q, a = question_key(question), question_key(answer)
    if len(a) >= 12 and a in q:
        return True
    a_words = _WORDS.findall(a)
    if len(a_words) >= 4:  # a long answer mostly contained in the question is a leak even when not verbatim
        q_words = set(_WORDS.findall(q))
        if sum(w in q_words for w in a_words) / len(a_words) >= 0.9:
            return True
    return False
