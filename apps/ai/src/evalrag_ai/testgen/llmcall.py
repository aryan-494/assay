"""One strict, accounted JSON model call with bounded repair, plus the call ledger.

`run_json` never returns unvalidated output: it returns what `parser` produced, or raises StructuredOutputError
(after at most `repairs` repair attempts). A model failure is never turned into an approval anywhere downstream.
"""
from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar
from uuid import UUID

import psycopg

from evalrag_ai.agent.structured import MAX_RESPONSE_CHARS, StructuredOutputError
from evalrag_ai.core.logging import kv
from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.ingestion.errors import OwnershipLost
from evalrag_ai.providers.llm import ChatModel, LLMBadResponse, LLMDone, LLMRequest
from evalrag_ai.testgen.errors import BudgetExceeded

log = logging.getLogger(__name__)
T = TypeVar("T")

PURPOSES = {"testgen", "judge"}  # llm_calls.purpose values (both already allowed by the schema)


class Ledger:
    """Reserve a durable call slot before contacting a model, then record reported usage in that slot.

    Reservations survive retries and crashes. Unknown usage stays zero with price_known=false and latency_ms=NULL.
    The job row serializes reservations with ownership changes; no transaction spans a model call.
    """

    def __init__(self, conn: psycopg.Connection, workspace_id: UUID, job_id: UUID, max_calls: int, deadline: float, *, worker_id: str) -> None:
        self._conn, self._ws, self._job = conn, workspace_id, job_id
        self._worker_id = worker_id
        self.max_calls, self.deadline = max_calls, deadline  # deadline: absolute time.monotonic()
        with tenant_tx(conn, workspace_id):
            self.calls = conn.execute("SELECT count(*) AS n FROM llm_calls WHERE job_id = %s", (job_id,)).fetchone()["n"]
        self.session_calls = 0
        self.by_purpose: dict[str, int] = {}
        self.embeddings = 0
        self.input_tokens = self.output_tokens = 0

    def reserve(self, purpose: str, llm: ChatModel) -> int:
        assert purpose in PURPOSES
        if time.monotonic() >= self.deadline:
            raise BudgetExceeded("runtime")
        with tenant_tx(self._conn, self._ws):
            owned = self._conn.execute(
                "SELECT 1 FROM jobs WHERE id = %s AND status = 'running' AND locked_by = %s FOR UPDATE",
                (self._job, self._worker_id),
            ).fetchone()
            if owned is None:
                raise OwnershipLost
            # Re-read under the job lock: another attempt may have reserved calls.
            self.calls = self._conn.execute("SELECT count(*) AS n FROM llm_calls WHERE job_id = %s", (self._job,)).fetchone()["n"]
            if self.calls >= self.max_calls:
                raise BudgetExceeded("model_calls")
            if time.monotonic() >= self.deadline:
                raise BudgetExceeded("runtime")
            row = self._conn.execute(
                """INSERT INTO llm_calls (workspace_id, job_id, purpose, provider, model, input_tokens, output_tokens, latency_ms, cost_usd, price_known)
                   VALUES (%s, %s, %s, %s, %s, 0, 0, NULL, 0, false) RETURNING id""",
                (self._ws, self._job, purpose, llm.provider, llm.model),
            ).fetchone()
        self.calls += 1
        self.session_calls += 1
        self.by_purpose[purpose] = self.by_purpose.get(purpose, 0) + 1
        return row["id"]

    def record(self, call_id: int, done: LLMDone, latency_ms: int) -> None:
        # This updates only our own reservation. It is valid to account for usage
        # returned after a job was reaped; candidate writes still require ownership.
        with tenant_tx(self._conn, self._ws):
            updated = self._conn.execute(
                """UPDATE llm_calls SET input_tokens = %s, output_tokens = %s, latency_ms = %s
                   WHERE id = %s AND job_id = %s AND latency_ms IS NULL""",
                (done.input_tokens or 0, done.output_tokens or 0, latency_ms, call_id, self._job),
            )
            if updated.rowcount != 1:
                raise OwnershipLost
        self.input_tokens += done.input_tokens or 0
        self.output_tokens += done.output_tokens or 0


def _collect(llm: ChatModel, request: LLMRequest) -> tuple[str, LLMDone]:
    parts: list[str] = []
    size = 0
    done: LLMDone | None = None
    stream = llm.stream(request)
    try:
        for item in stream:
            if isinstance(item, LLMDone):
                done = item
                break
            if not isinstance(item, str):
                raise LLMBadResponse("Unexpected stream item.")
            size += len(item)
            if size > MAX_RESPONSE_CHARS * 2:
                raise StructuredOutputError("oversized")
            parts.append(item)
    finally:
        close = getattr(stream, "close", None)
        if close:
            close()
    if done is None:
        raise LLMBadResponse("Incomplete model response.")
    return "".join(parts), done


def run_json(
    llm: ChatModel, ledger: Ledger, purpose: str, system: str, payload: dict[str, Any], parser: Callable[[str], T], *,
    max_tokens: int, temperature: float, repairs: int, call_deadline_seconds: float, checkpoint: Callable[[], None],
) -> T:
    """Call the model, parse strictly, and on a format problem retry up to `repairs` times naming only the error CATEGORY."""
    category: str | None = None
    for attempt in range(repairs + 1):
        checkpoint()
        call_id = ledger.reserve(purpose, llm)
        body = payload if attempt == 0 else {**payload, "format_error": category}
        request = LLMRequest(
            system=system, user=json.dumps(body, ensure_ascii=False), max_output_tokens=max_tokens, temperature=temperature,
            deadline=min(ledger.deadline, time.monotonic() + call_deadline_seconds), response_format="json",
        )
        started = time.monotonic()
        try:
            text, done = _collect(llm, request)
            latency = int((time.monotonic() - started) * 1000)
            ledger.record(call_id, done, latency)  # record usage before rejecting unusable output
            if done.finish_reason == "length":
                raise StructuredOutputError("truncated")
            return parser(text)
        except StructuredOutputError as exc:
            category = exc.category
            log.info("model output rejected " + kv(purpose=purpose, category=category, attempt=attempt))
    raise StructuredOutputError(category or "invalid")
