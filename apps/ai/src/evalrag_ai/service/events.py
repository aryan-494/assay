"""Verified-only internal SSE encoder.

Authorization and persistence are owned by callers. This layer enforces
the stream shape and prevents provisional generator text escaping the service.
"""

from __future__ import annotations

import json
import math
import re
from typing import TYPE_CHECKING
from uuid import UUID

if TYPE_CHECKING:
    from evalrag_ai.agent.types import AnswerEvent, AnswerResult

MAX_FRAME_BYTES = 1024 * 1024
KEEP_ALIVE = b": keep-alive\n\n"
_NODES = {"classify", "rewrite", "retrieve", "grade", "evidence",
          "generate", "verify", "finalize"}
_ROUTES = {None, "in_scope", "chitchat", "unsafe"}
_REFUSALS = {"no_evidence", "insufficient_evidence", "insufficient_context",
             "uncited_answer", "provider_blocked", "unsafe", "ungrounded",
             "unverifiable"}
_ERRORS = {"cancelled", "llm_config", "llm_unavailable", "llm_timeout",
           "llm_blocked", "llm_bad_response", "llm_error",
           "agent_budget_exhausted", "evidence_integrity",
           "retrieval_failed", "run_persistence_failed",
           "verification_incomplete", "internal_error", "deadline_exceeded"}
_MARKER = re.compile(r"\[([0-9]+)\]")
_CHITCHAT = ("Hello! I answer questions using the documents in your "
             "workspace. Ask me something about them.")


class StreamProtocolError(Exception):
    """Internal stream violation. Do not include untrusted event contents."""


def _check(condition):
    if not condition:
        raise StreamProtocolError


def _duration(value):
    _check(type(value) in (float, int) and 0 <= value <= 3_600_000
           and math.isfinite(value))
    return round(value)


def _uuid(value):
    _check(isinstance(value, UUID) and value.int != 0)
    return str(value)


def _text(value, maximum, *, nonempty=False):
    _check(isinstance(value, str) and len(value) <= maximum
           and (not nonempty or bool(value.strip())))
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise StreamProtocolError from None
    return value


def _page(value):
    _check(value is None or (type(value) is int and 0 <= value <= 100_000))
    return value


def _citation(c):
    _check(type(c.ordinal) is int and 1 <= c.ordinal <= 20)
    try:
        _check(type(c.score) in (int, float) and math.isfinite(c.score))
    except OverflowError:
        raise StreamProtocolError from None
    first, last = _page(c.page_start), _page(c.page_end)
    _check(first is None or last is None or first <= last)
    return {
        "ordinal": c.ordinal,
        "chunkId": _uuid(c.chunk_id),
        "documentId": _uuid(c.document_id),
        "filename": _text(c.filename, 255, nonempty=True),
        "pageStart": first,
        "pageEnd": last,
        "snippet": _text(c.snippet, 240),
        "score": c.score,
    }


def final_payload(result: AnswerResult, expected_run: UUID) -> dict:
    _check(result.run_id == expected_run and result.stats.run_recorded is True)
    _check(type(result.refused) is bool and type(result.truncated) is bool)
    _check(result.grounded is None or type(result.grounded) is bool)
    _check(result.route in _ROUTES)
    _check(type(result.regenerations) is int and 0 <= result.regenerations <= 2)
    answer = _text(result.answer, 100_000, nonempty=True)
    _check(len(result.citations) <= 20)
    citations = [_citation(c) for c in result.citations]
    ordinals = {str(c["ordinal"]) for c in citations}
    markers = set(_MARKER.findall(answer))
    _check(len(ordinals) == len(citations) and ordinals == markers)
    if result.refused:
        _check(result.grounded is not True and not citations and not result.truncated
               and result.refusal_reason in _REFUSALS
               and (result.grounded is False) == (result.refusal_reason == "ungrounded"))
    elif result.route == "chitchat":
        _check(result.grounded is None and not citations and not result.truncated
               and result.refusal_reason is None and answer == _CHITCHAT
               and result.agent is not None and result.agent.generations == 0)
    else:
        _check(result.route == "in_scope" and result.grounded is True
               and bool(citations) and result.refusal_reason is None
               and not result.invalid_markers and not result.malformed_markers)

    return {
        "runId": _uuid(expected_run), "answer": answer,
        "refused": result.refused, "refusalReason": result.refusal_reason,
        "grounded": result.grounded, "regenerations": result.regenerations,
        "truncated": result.truncated, "route": result.route,
        "latencyMs": _duration(result.stats.total_ms), "citations": citations,
    }


class VerifiedEventEncoder:
    """One encoder per run. All data is serialized anew as JSON."""

    def __init__(self, run_id: UUID):
        _uuid(run_id)
        self._run_id = run_id
        self._sequence = 0
        self._open_step = None
        self._finalized = False
        self._terminal = False

    @property
    def terminal(self) -> bool:
        return self._terminal

    def _frame(self, name: str, data: dict) -> bytes:
        number = self._sequence + 1
        try:
            payload = json.dumps(data, ensure_ascii=False, allow_nan=False,
                                 separators=(",", ":"))
            frame = f"id: {number}\nevent: {name}\ndata: {payload}\n\n".encode("utf-8")
        except (ValueError, TypeError, UnicodeError, OverflowError):
            raise StreamProtocolError from None
        _check(len(frame) <= MAX_FRAME_BYTES)
        self._sequence = number
        return frame

    def start(self) -> bytes:
        _check(self._sequence == 0 and not self._terminal)
        return self._frame("run.started", {"runId": str(self._run_id), "cache": "none"})

    def fail(self, code: str) -> bytes:
        _check(self._sequence > 0 and not self._terminal)
        if not isinstance(code, str) or code not in _ERRORS:
            code = "internal_error"
        frame = self._frame("error", {"code": code, "message": "The answer could not be completed."})
        self._terminal = True
        return frame

    def accept(self, event: AnswerEvent) -> bytes:
        _check(self._sequence > 0 and not self._terminal
               and event.run_id == self._run_id)
        if event.kind == "step":
            _check(not self._finalized and event.node in _NODES)
            if event.status == "start":
                _check(self._open_step is None)
                frame = self._frame("step.started", {"node": event.node})
                self._open_step = event.node
                return frame
            _check(event.status == "end" and self._open_step == event.node)
            # Deliberately expose only the step name and duration. The
            # richer metadata stays in the tenant-scoped run_steps table.
            frame = self._frame("step.completed", {
                "node": event.node, "durationMs": _duration(event.elapsed_ms),
                "summary": {},
            })
            self._open_step = None
            self._finalized = event.node == "finalize"
            return frame
        if event.kind == "final":
            _check(self._open_step is None and self._finalized and event.result is not None)
            frame = self._frame("final", final_payload(event.result, self._run_id))
            self._terminal = True
            return frame
        if event.kind == "error":
            return self.fail(event.code or "internal_error")
        # Includes token events. The service supports verified runs only.
        raise StreamProtocolError
