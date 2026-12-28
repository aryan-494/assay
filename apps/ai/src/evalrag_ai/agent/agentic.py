"""Corrective-RAG driver: classify, rewrite, retrieve, grade, retry.

`AgenticRun` extends the Day 10 run. Every node is a generator method,
so the plain driver (`drive`) and the LangGraph driver call exactly the
same code, and both ask `route()` (the single table in `flow.py`) what
runs next. Utility-model output is parsed strictly and never streamed.
"""

from __future__ import annotations

import time

from collections.abc import Iterator
from dataclasses import replace

from evalrag_ai.agent import runs
from evalrag_ai.agent.agentic_limits import (
    Budget,
    BudgetExhausted,
    validate_history,
)
from evalrag_ai.agent.context import (
    _encode,
    build_user_message,
    clean_text,
)
from evalrag_ai.agent.errors import EvidenceIntegrityError
from evalrag_ai.agent.evidence import verify_evidence
from evalrag_ai.agent.flow import START, FlowState, next_node
from evalrag_ai.agent.pipeline import (
    _Cancelled,
    _LLM_MESSAGES,
    _Run,
)
from evalrag_ai.agent.retrievers import validate_context_chunks
from evalrag_ai.agent.telemetry import TelemetryMixin
from evalrag_ai.agent.verification import UNGROUNDED, VerifyMixin
from evalrag_ai.agent.structured import (
    MAX_RESPONSE_CHARS,
    StructuredOutputError,
    normalize_query,
    parse_classification,
    parse_grades,
    parse_rewrite,
)
from evalrag_ai.agent.types import (
    AgentStats,
    AnswerEvent,
    AnswerResult,
    AnswerStats,
)
from evalrag_ai.ingestion.errors import EmbeddingError
from evalrag_ai.providers.llm import (
    LLMBadResponse,
    LLMBlocked,
    LLMDone,
    LLMError,
    LLMRequest,
    LLMTimeout,
)
from evalrag_ai.retrieval.errors import RetrievalError



def _grade_payload(chunks, limits):
    """Bound the serialized passage array, preserving retrieval order."""
    batch = []
    payload = []

    for chunk in chunks:
        text = clean_text(chunk.content).strip()[
            :limits.max_grade_passage_chars
        ]

        if not text:
            continue

        n = len(batch) + 1
        entry = {"n": n, "text": text}

        if len(_encode(payload + [entry])) > limits.max_grade_context_chars:
            if payload:
                break

            # Fit the highest-ranked passage instead of rejecting it.
            low, high = 0, len(text)

            while low < high:
                mid = (low + high + 1) // 2
                candidate = [{"n": n, "text": text[:mid]}]

                if len(_encode(candidate)) <= limits.max_grade_context_chars:
                    low = mid
                else:
                    high = mid - 1

            if low == 0:
                break

            entry["text"] = text[:low]

        batch.append(chunk)
        payload.append(entry)

    return batch, payload


CHITCHAT = (
    "Hello! I answer questions using the documents in your "
    "workspace. Ask me something about them."
)

UNSAFE = "I can't help with that request."

BLOCKED = (
    "The language model provider declined to process this request."
)

# Reciprocal-rank-fusion constant for merging per-query rankings.
_RRF_K = 60


def _refusal_text(searches: int) -> str:
    noun = "search" if searches == 1 else "searches"

    return (
        f"I ran {searches} {noun} over your documents and could "
        "not find supporting evidence for this question. "
        "Consider uploading a document that covers it."
    )


UNVERIFIABLE = (
    "I could not verify an answer against your documents, so I am "
    "not publishing one."
)


class AgenticRun(TelemetryMixin, VerifyMixin, _Run):
    _unverifiable = False

    def __init__(self, pipeline, *args, history=None):
        self.history = validate_history(history)
        self.budget = Budget(
            pipeline.agentic, verify_limits=pipeline.verify
        )
        self.calls: list[runs.LLMCallRecord] = []

        self.route_label = None
        self.preset = None  # (answer, refused, reason)
        self.go_generate = False

        self.pending = []  # verified, not yet graded
        self.graded: dict = {}  # chunk_id -> relevant
        self.relevant_chunks = []
        self.current_queries: tuple[str, ...] = ()
        self.seen_candidates = 0
        self.rewrite_note = None

        super().__init__(pipeline, *args)

    # ---- Day 10 hooks -------------------------------------------

    def _extra_configuration(self):
        p = self.p

        config = {
            "agentic": p.agentic.as_config(),
            "utility_provider": p.utility_llm.provider,
            "utility_model": p.utility_llm.model,
            "history_turns": len(self.history),
        }

        if p.verify is not None:
            config["verify"] = p.verify.as_config()
            config["judge_provider"] = p.judge_llm.provider
            config["judge_model"] = p.judge_llm.model

        return config

    @property
    def ready_to_generate(self):
        return self.error is None and self.go_generate

    def _step(self, node, status, elapsed=None, data=None):
        if status == "start":
            self._telemetry_start(node)
        else:
            if node == "generate" and self.verifying:
                self._end_attempt()

            self._telemetry_end(
                node, elapsed, self._step_output(node, data)
            )

        return AnswerEvent(
            "step",
            self.run_id,
            node=node,
            status=status,
            elapsed_ms=elapsed,
            data=data,
        )

    def _step_output(self, node, data):
        """Persisted step metadata: counters and fixed labels only."""

        out = dict(data or {})

        if node == "generate":
            out.setdefault("attempt", max(1, self.budget.generation_calls))
            out["tokens_known"] = (
                self.done is not None
                and self.done.input_tokens is not None
                and self.done.output_tokens is not None
            )

        elif node == "finalize":
            out["outcome"] = (
                "error" if self.error else
                "refused" if getattr(
                    self, "_finalizing_refused", False
                ) else "answered"
            )

        return out or None

    def _after_persist(self, recorded):
        # Flush a node left open by cancellation, or the finalize node
        # itself, while the pipeline lock is still held.
        self._telemetry_flush()

    # ---- flow ---------------------------------------------------

    def flow_state(self) -> FlowState:
        return FlowState(
            failed=self.error is not None or self.preset is not None,
            route=self.route_label,
            pending_grade=len(self.pending),
            relevant=len(self.relevant_chunks),
            min_relevant=self.p.agentic.min_relevant,
            can_retry=self.budget.can_retry(),
            verify=self.verifying,
            has_draft=self.has_draft,
            verdict=self.verdict,
            can_regenerate=self.budget.can_regenerate(),
        )

    def route(self, node: str) -> str:
        nxt = next_node(node, self.flow_state())

        if nxt == "generate":
            self.go_generate = True

        return nxt

    def drive(self) -> Iterator[AnswerEvent]:
        node = START

        while node != "finalize":
            yield from getattr(self, node)()
            node = self.route(node)

        yield from self.finalize()

    # ---- utility calls ------------------------------------------

    def _collect(
        self, purpose, system, user, max_tokens, repair, llm=None
    ):
        """One logical utility call. Never yields model text."""

        request = LLMRequest(
            system,
            user,
            max_tokens,
            0.0,
            self.deadline,
            response_format="json",
        )

        llm = llm or self.p.utility_llm
        started = self.p.clock()
        stream = iterator = done = None
        parts = []
        size = 0
        oversized = False

        runs._idle(self.p.conn)

        try:
            stream = llm.stream(request)
            iterator = iter(stream)

            for item in iterator:
                self._check_deadline()

                if done is not None:
                    raise LLMBadResponse(
                        "Unexpected data after completion."
                    )

                if isinstance(item, LLMDone):
                    done = item
                    continue

                if not isinstance(item, str):
                    raise LLMBadResponse("Invalid stream item.")

                size += len(item)

                if size > MAX_RESPONSE_CHARS:
                    oversized = True
                    break

                parts.append(item)

        finally:
            resources = (
                (iterator,) if iterator is stream
                else (iterator, stream)
            )
            for resource in resources:
                close = getattr(resource, "close", None)

                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass

            self.calls.append(runs.LLMCallRecord(
                purpose=purpose,
                provider=llm.provider,
                model=llm.model,
                latency_ms=int(self._ms(started)),
                input_tokens=done.input_tokens if done else None,
                output_tokens=done.output_tokens if done else None,
                repair=repair,
            ))

        self._check_deadline()

        if oversized:
            raise StructuredOutputError("oversized")

        if done is None:
            raise LLMBadResponse("Incomplete model response.")

        if done.finish_reason == "length":
            raise StructuredOutputError("truncated")

        return "".join(parts)

    def _utility(
        self, purpose, payload, parser, max_tokens, llm=None
    ):
        system = self.p.utility_prompts[purpose]
        category = None

        for attempt in (0, 1):
            repair = attempt == 1

            self._check_deadline()

            try:
                self.budget.reserve_call(
                    repair=repair, purpose=purpose
                )
            except BudgetExhausted:
                if repair:
                    # No repair budget: report the original problem.
                    raise StructuredOutputError(category) from None

                raise

            body = (
                payload
                if not repair
                else {**payload, "format_error": category}
            )

            try:
                text = self._collect(
                    purpose, system, _encode(body), max_tokens,
                    repair, llm,
                )
                return parser(text)
            except StructuredOutputError as exc:
                if repair:
                    raise

                category = exc.category

    def _node_failure(self, exc, fallback="llm_error"):
        self._step_failed = True

        if isinstance(exc, _Cancelled):
            self._fail("cancelled", "The request was cancelled.")

        elif isinstance(exc, LLMBlocked):
            # A provider rejection is final: never continue past it.
            self.preset = (BLOCKED, True, "provider_blocked")

        elif isinstance(exc, LLMError):
            self._llm_failure(exc)

        elif isinstance(exc, StructuredOutputError):
            self._fail(
                "llm_bad_response", _LLM_MESSAGES["llm_bad_response"]
            )

        elif isinstance(exc, BudgetExhausted):
            self._fail(
                "agent_budget_exhausted",
                "The agent call budget was exhausted.",
            )

        elif isinstance(exc, EvidenceIntegrityError):
            self._fail(
                "evidence_integrity",
                "Retrieved evidence could not be verified.",
            )

        elif isinstance(exc, (RetrievalError, EmbeddingError)):
            self._fail(
                "retrieval_failed",
                "The document retrieval operation failed.",
            )

        else:
            if fallback == "retrieval_failed":
                self._fail(
                    "retrieval_failed",
                    "The document retrieval operation failed.",
                )
            else:
                self._fail("llm_error", _LLM_MESSAGES["llm_error"])

    def _history_payload(self):
        return [dict(turn) for turn in self.history]

    # ---- nodes ----------------------------------------------------

    def classify(self):
        yield self._step("classify", "start")
        started = self.p.clock()
        data = None

        try:
            label = self._utility(
                "classify",
                {
                    "question": self.question,
                    "history": self._history_payload(),
                },
                parse_classification,
                self.p.agentic.classify_max_tokens,
            )

            self.route_label = label
            data = {"label": label}

            if label == "chitchat":
                self.preset = (CHITCHAT, False, None)
            elif label == "unsafe":
                self.preset = (UNSAFE, True, "unsafe")

        except Exception as exc:
            self._node_failure(exc)

        yield self._step(
            "classify", "end", self._ms(started), data
        )

    def rewrite(self):
        yield self._step("rewrite", "start")
        started = self.p.clock()
        data = None

        try:
            first = self.budget.rounds == 0
            earlier = tuple(sorted(self.budget.queries))

            queries = self._utility(
                "rewrite",
                {
                    "question": self.question,
                    "history": self._history_payload(),
                    "previous_queries": list(
                        self.previous_queries
                    ),
                },
                lambda text: parse_rewrite(
                    text,
                    previous=() if first else earlier,
                ),
                self.p.agentic.rewrite_max_tokens,
            )

            limits = self.p.agentic
            chosen = []

            if first:
                # The original question is always searched first.
                chosen.append(self.question)
                self.budget.queries.add(
                    normalize_query(self.question)
                )

            room = min(
                limits.max_queries_per_round - len(chosen),
                self.budget.queries_left(),
            )

            for query in queries:
                key = normalize_query(query)

                if room <= 0:
                    break

                if key in self.budget.queries:
                    continue

                self.budget.queries.add(key)
                chosen.append(query)
                room -= 1

            if not chosen:
                raise StructuredOutputError("not_novel")

            self.current_queries = tuple(chosen)
            self.previous_queries = (
                *self.previous_queries, *chosen[-3:]
            )[-8:]

            data = {"queries": len(chosen)}

        except Exception as exc:
            self._node_failure(exc)

        yield self._step(
            "rewrite", "end", self._ms(started), data
        )

    previous_queries: tuple[str, ...] = ()

    def _accumulate(self, key, started):
        self.metrics[key] = round(
            self.metrics.get(key, 0.0) + self._ms(started), 2
        )

    def retrieve(self):
        yield self._step("retrieve", "start")
        started = self.p.clock()
        data = None

        try:
            self._check_deadline()
            limits = self.p.agentic
            top_k = self.limits.top_k
            self.budget.rounds += 1

            fused: dict = {}
            first_seen: dict = {}
            order = 0

            for query in self.current_queries:
                self._check_deadline()

                found = validate_context_chunks(
                    self.p.retriever.retrieve(
                        self.ws,
                        query,
                        top_k=top_k,
                        index_config_id=self.cfg,
                    ),
                    top_k,
                )

                for chunk in found:
                    key = chunk.chunk_id
                    fused[key] = fused.get(key, 0.0) + 1.0 / (
                        _RRF_K + chunk.retrieval_rank
                    )

                    if key not in first_seen:
                        first_seen[key] = (order, chunk)
                        order += 1

            self._accumulate("retrieval_ms", started)
            self._check_deadline()

            ranked = sorted(
                fused,
                key=lambda k: (-fused[k], first_seen[k][0]),
            )

            self.seen_candidates += sum(
                1 for k in ranked if k not in self.graded
                and all(k != c.chunk_id for c in self.relevant_chunks)
            )

            fresh = [
                first_seen[k][1] for k in ranked
                if k not in self.graded
            ][: min(
                limits.grade_pool,
                self.budget.grade_candidates_left(),
            )]

            fresh = [
                replace(chunk, retrieval_rank=rank)
                for rank, chunk in enumerate(fresh, 1)
            ]

            self.metrics["retrieved"] = (
                self.metrics.get("retrieved", 0) + len(fresh)
            )

            if fresh:
                evidence_started = self.p.clock()

                try:
                    # Evidence is verified against PostgreSQL before
                    # any passage reaches the grader.
                    fresh = verify_evidence(
                        self.p.conn,
                        self.ws,
                        self.cfg,
                        fresh,
                        top_k=len(fresh),
                    )
                finally:
                    self._accumulate("evidence_ms", evidence_started)

            self.pending = list(fresh)
            data = {
                "queries": len(self.current_queries),
                "candidates": len(fresh),
            }

        except Exception as exc:
            self.pending = []
            self._node_failure(exc, "retrieval_failed")

        yield self._step(
            "retrieve", "end", self._ms(started), data
        )

    def grade(self):
        yield self._step("grade", "start")
        started = self.p.clock()
        data = None

        try:
            limits = self.p.agentic
            batch, payload = _grade_payload(self.pending, limits)

            self.pending = []

            if not batch:
                raise EvidenceIntegrityError(
                    "No gradable evidence."
                )

            # The grader sees the ORIGINAL question, never a rewrite.
            verdicts = self._utility(
                "grade",
                {"question": self.question, "passages": payload},
                lambda text: parse_grades(text, len(batch)),
                limits.grade_max_tokens,
            )

            self.budget.graded += len(batch)

            for chunk, relevant in zip(batch, verdicts):
                self.graded[chunk.chunk_id] = relevant

                if relevant:
                    self.relevant_chunks.append(chunk)

            data = {
                "graded": len(batch),
                "relevant": sum(verdicts),
            }

        except Exception as exc:
            self.pending = []
            self._node_failure(exc)

        yield self._step(
            "grade", "end", self._ms(started), data
        )

    # ---- generation ----------------------------------------------

    def generate(self):
        if not self.ready_to_generate:
            return

        yield self._step("evidence", "start")
        started = self.p.clock()

        try:
            self._check_deadline()

            chosen = [
                replace(chunk, retrieval_rank=rank)
                for rank, chunk in enumerate(
                    self.relevant_chunks[: self.limits.top_k], 1
                )
            ]

            # Retained evidence may be stale by now: verify again so
            # deleted or changed chunks never reach generation.
            verified = verify_evidence(
                self.p.conn,
                self.ws,
                self.cfg,
                chosen,
                top_k=len(chosen),
            )

            self.context = build_user_message(
                self.question,
                verified,
                max_passage_chars=self.limits.max_passage_chars,
                max_context_chars=self.limits.max_context_chars,
            )

            self.metrics["context_chunks"] = len(
                self.context.passages
            )
            self.metrics["context_chars"] = (
                self.context.context_chars
            )
            self.metrics["truncated_passages"] = sum(
                p.truncated for p in self.context.passages
            )

            if not self.context.passages:
                self.go_generate = False
                self.context = None

        except Exception as exc:
            self._node_failure(exc, "retrieval_failed")

        yield self._step(
            "evidence", "end", self._ms(started)
        )

        if self.error is None and self.go_generate:
            if self.verifying:
                try:
                    self.budget.reserve_generation()
                except BudgetExhausted as exc:
                    self._node_failure(exc)
                    return

                self._begin_attempt()

            try:
                yield from super().generate()
            finally:
                if self.verifying:
                    self._end_attempt()

    # ---- completion ----------------------------------------------

    def _agent_stats(self):
        return AgentStats(
            retrieval_rounds=self.budget.rounds,
            unique_queries=len(self.budget.queries),
            graded=len(self.graded),
            relevant=len(self.relevant_chunks),
            logical_calls=len(self.calls)
            + (
                1
                if self.metrics.get("generation_attempted")
                and not self.verifying
                else 0
            ),
            repair_calls=self.budget.repairs,
            generations=self.budget.generation_calls,
            verifications=self.budget.verify_calls,
            regenerations=self.budget.regenerations,
        )

    def _summary(self):
        stats = self._agent_stats()

        return {
            "route": self.route_label or "none",
            "retrieval_rounds": stats.retrieval_rounds,
            "unique_queries": stats.unique_queries,
            "graded": stats.graded,
            "relevant": stats.relevant,
            "logical_calls": stats.logical_calls,
            "repair_calls": stats.repair_calls,
            "steps_recorded": self.steps_recorded,
            "steps_dropped": self.steps_dropped,
            **(
                {
                    "generations": stats.generations,
                    "verifications": stats.verifications,
                    "regenerations": stats.regenerations,
                }
                if self.verifying else {}
            ),
        }

    def _grounded(self):
        if not self.verifying or self.error is not None:
            return None

        if self.preset is not None:
            return False if self.preset[2] == "ungrounded" else None

        return True if self._verified_ok else None

    def _call(self):
        # With verification every generation is an ordered entry in
        # `self.calls`; the legacy single-call path would duplicate it.
        if self.verifying:
            return None

        return super()._call()

    def _is_canned_chitchat(self, answer):
        return (
            self.route_label == "chitchat"
            and self.preset == (CHITCHAT, False, None)
            and answer == CHITCHAT
            and self.budget.generation_calls == 0
        )

    def _complete(self, answer, refused):
        self._finalizing_refused = refused

        if (
            self.verifying
            and self.error is None
            and answer is not None
            and not refused
            and not self._is_canned_chitchat(answer)
        ):
            if self._verified_ok:
                try:
                    self._check_deadline()

                    passages = self.context.passages
                    verify_evidence(
                        self.p.conn,
                        self.ws,
                        self.cfg,
                        [p.chunk for p in passages],
                        top_k=len(passages),
                    )

                    self._check_deadline()

                except Exception as exc:
                    self._node_failure(exc)

            elif not self.p.record_runs:
                # Publication must also be safe without DB persistence.
                self._fail(
                    "verification_incomplete",
                    "The answer could not be verified.",
                )

        super()._complete(answer, refused)

    def _persist(self, answer, refused):
        grounded = self._grounded()

        if (
            self.verifying
            and self.error is None
            and answer is not None
            and not refused
            and not self._verified_ok
            and not self._is_canned_chitchat(answer)
        ):
            # Defence in depth: no unverified answer is ever stored.
            raise runs.RunPersistenceError(
                "Unverified answer cannot be recorded."
            )

        runs.finish_run(
            self.p.conn,
            self.ws,
            self.run_id,
            status="failed" if self.error else "succeeded",
            answer=None if self.error else answer,
            refused=False if self.error else refused,
            error=self.error[0] if self.error else None,
            latency_ms=int(self.metrics["total_ms"]),
            call=self._call(),
            calls=tuple(self.calls),
            summary=self._summary(),
            retrieval_retries=self.budget.retries_used,
            grounded=grounded,
            regenerations=self.budget.regenerations,
        )

    def finalize(self):
        if self.closed:
            return

        if (
            self.error is None
            and self.preset is None
            and not self.go_generate
        ):
            # The flow stopped without enough relevant evidence.
            reason = (
                "insufficient_evidence"
                if self.seen_candidates
                else "no_evidence"
            )

            self.preset = (
                _refusal_text(self.budget.rounds),
                True,
                reason,
            )

        if self.verifying and self.error is None and self.preset is None:
            if self.verdict == "unsupported":
                self.preset = (UNGROUNDED, True, "ungrounded")
            elif self.verdict == "skipped" and self._unverifiable:
                self.preset = (UNVERIFIABLE, True, "unverifiable")
            elif self.verdict is None:
                self._fail(
                    "verification_incomplete",
                    "The answer could not be verified.",
                )

        if self.error is not None or self.preset is None:
            for event in super().finalize():
                yield self._decorate(event)

            return

        yield self._step("finalize", "start")

        answer, refused, reason = self.preset

        try:
            self._check_deadline()
        except (_Cancelled, LLMTimeout) as exc:
            self._node_failure(exc)

        self._complete(answer, refused)

        yield self._step(
            "finalize", "end", self.metrics["total_ms"]
        )

        if self.error:
            yield AnswerEvent(
                "error",
                self.run_id,
                code=self.error[0],
                message=self.error[1],
            )
            return

        self.result = AnswerResult(
            run_id=self.run_id,
            answer=answer,
            citations=(),
            refused=refused,
            refusal_reason=reason,
            truncated=False,
            invalid_markers=(),
            malformed_markers=0,
            stats=AnswerStats(**self.metrics),
            route=self.route_label,
            agent=self._agent_stats(),
            grounded=self._grounded(),
            regenerations=self.budget.regenerations,
        )

        yield AnswerEvent(
            "final", self.run_id, result=self.result
        )

    def _decorate(self, event):
        if event.kind != "final" or event.result is None:
            return event

        self.result = replace(
            event.result,
            route=self.route_label,
            agent=self._agent_stats(),
            grounded=self._grounded(),
            regenerations=self.budget.regenerations,
        )

        return replace(event, result=self.result)
