"""Turn model-provided quotes into exact, verified character spans of the parsed document text.

The model only ever supplies a quote and the passage it came from. The span is computed here, and it is accepted
only when it is exact, unique in the document, and a real slice of the parsed text. Nothing the model says about
positions is trusted (it is never asked for any).
"""
from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from evalrag_ai.testgen.schemas import GeneratedCase

MIN_QUOTE_CHARS = 25


class GroundingError(Exception):
    """The evidence is not acceptable. `reason` is a fixed category; it never contains document text."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class PassageRef:
    """A passage shown to the model: a chunk of one document, with its position in the parsed text."""

    n: int
    chunk_id: UUID
    document_id: UUID
    text: str
    char_start: int
    char_end: int


@dataclass(frozen=True, slots=True)
class Span:
    document_id: UUID
    char_start: int
    char_end: int
    text: str
    passage: int


def _find_all(haystack: str, needle: str, limit: int = 2) -> list[int]:
    out: list[int] = []
    i = haystack.find(needle)
    while i != -1 and len(out) < limit:
        out.append(i)
        i = haystack.find(needle, i + 1)
    return out


def check_passage_integrity(p: PassageRef, doc_text: str) -> None:
    """The chunk text must equal the parsed text at its recorded offsets; otherwise the parse and the index disagree."""
    if not (0 <= p.char_start < p.char_end <= len(doc_text)) or doc_text[p.char_start : p.char_end] != p.text:
        raise GroundingError("source_mismatch")


def ground(case: GeneratedCase, case_type: str, passages: list[PassageRef], doc_texts: dict[UUID, str]) -> list[Span]:
    """Validated spans for `case`, or GroundingError."""
    by_n = {p.n: p for p in passages}
    spans: list[Span] = []
    for q in case.evidence:
        p = by_n.get(q.passage)
        if p is None:
            raise GroundingError("evidence_unknown_passage")
        if len(q.quote) < MIN_QUOTE_CHARS:
            raise GroundingError("evidence_too_short")
        doc = doc_texts.get(p.document_id)
        if doc is None:
            raise GroundingError("source_missing")
        check_passage_integrity(p, doc)
        inside = _find_all(p.text, q.quote)
        if not inside:
            raise GroundingError("evidence_fabricated")  # not verbatim in the passage the model was shown
        if len(_find_all(doc, q.quote)) > 1:  # also covers a repeat inside the passage
            raise GroundingError("evidence_ambiguous")  # the same text occurs more than once, so it does not identify a location
        start = p.char_start + inside[0]
        end = start + len(q.quote)
        if doc[start:end] != q.quote:
            raise GroundingError("evidence_span_invalid")
        spans.append(Span(p.document_id, start, end, q.quote, q.passage))

    ordered = sorted(spans, key=lambda s: (str(s.document_id), s.char_start))
    for a, b in zip(ordered, ordered[1:]):
        if a.document_id == b.document_id and b.char_start < a.char_end:
            raise GroundingError("evidence_overlap")

    used = {s.passage for s in spans}
    if case_type == "single_hop" and len(used) != 1:
        raise GroundingError("evidence_wrong_passage_count")
    if case_type == "multi_hop":
        if used != {p.n for p in passages} or len(passages) < 2:
            raise GroundingError("evidence_not_multi_passage")
    return spans
