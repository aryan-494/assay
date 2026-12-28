"""Retrieve, generate and finalize a grounded answer."""

from __future__ import annotations

import logging
import re
import threading
import time

from collections.abc import Iterator
from contextlib import closing
from dataclasses import replace
from uuid import UUID

from psycopg import pq

from evalrag_ai.agent import runs
from evalrag_ai.agent.citations import (
    StreamingCitationFilter,
    build_citations,
)
from evalrag_ai.agent.context import (
    build_user_message,
    validate_question,
)
from evalrag_ai.agent.errors import (
    AnswerError,
    AnswerFailed,
    EvidenceIntegrityError,
)
from evalrag_ai.agent.agentic_limits import AgenticLimits
from evalrag_ai.agent.evidence import verify_evidence
from evalrag_ai.agent.limits import AnswerLimits
from evalrag_ai.agent.prompts import DEFAULT_VERSION, load_prompt
from evalrag_ai.agent.retrievers import (
    HybridContextRetriever,
    RerankContextRetriever,
    validate_context_chunks,
)
from evalrag_ai.agent.types import (
    AnswerEvent,
    AnswerResult,
    AnswerStats,
    ContextRetriever,
)
from evalrag_ai.ingestion.errors import EmbeddingError
from evalrag_ai.providers.llm import (
    ChatModel,
    LLMBadResponse,
    LLMDone,
    LLMError,
    LLMRequest,
    LLMTimeout,
)
from evalrag_ai.retrieval.errors import (
    InvalidQuery,
    RetrievalError,
)


log = logging.getLogger(__name__)


NO_EVIDENCE = (
    "I could not find supporting evidence in your documents."
)

INSUFFICIENT = (
    "The retrieved passages do not contain enough information "
    "to answer this question."
)

UNCITED = (
    "I could not produce an answer with valid supporting citations."
)


_LLM_MESSAGES = {
    "llm_config": "The language model is not configured correctly.",
    "llm_unavailable": "The language model is unavailable.",
    "llm_timeout": "The answer generation deadline passed.",
    "llm_blocked": "The language model blocked the response.",
    "llm_bad_response": "The language model returned an invalid response.",
    "llm_error": "Language model generation failed.",
}


class _Cancelled(Exception):
    pass


class _Run:
    """Mutable internal state for one execution."""

    def __init__(
        self,
        pipeline,
        workspace_id,
        question,
        index_config_id,
        top_k,
        request_id,
    ):
        self.p = pipeline
        self.ws = workspace_id
        self.question = validate_question(question)

        if not isinstance(workspace_id, UUID):
            raise InvalidQuery("Invalid workspace.")

        self.limits = (
            pipeline.limits
            if top_k is None
            else replace(pipeline.limits, top_k=top_k)
        )

        self.started = pipeline.clock()

        self.deadline = (
            self.started + self.limits.deadline_seconds
        )

        self.run_id = runs.run_id_for(
            workspace_id,
            request_id,
        )

        self.cfg = runs.resolve_index_config(
            pipeline.conn,
            workspace_id,
            index_config_id,
        )

        self.cancel_requested = threading.Event()

        self.closed = False
        self.error = None
        self.result = None
        self.context = None
        self.filter = None
        self.done = None

        self.metrics = {
            "provider": pipeline.llm.provider,
            "model": pipeline.llm.model,
            "prompt_version": pipeline.prompt_version,
        }

        self._check_deadline()

        if pipeline.record_runs:
            configuration = {
                "prompt_version": pipeline.prompt_version,
                "llm_provider": pipeline.llm.provider,
                "llm_model": pipeline.llm.model,
                "top_k": self.limits.top_k,
                "max_output_tokens": self.limits.max_output_tokens,
                "temperature": self.limits.temperature,
                "max_passage_chars": self.limits.max_passage_chars,
                "max_context_chars": self.limits.max_context_chars,
                "deadline_seconds": self.limits.deadline_seconds,
            }

            configuration.update(self._extra_configuration())

            if request_id is not None:
                configuration["request_id"] = str(request_id)

            if isinstance(
                pipeline.retriever,
                (HybridContextRetriever, RerankContextRetriever),
            ):
                configuration["retrieval"] = (
                    pipeline.retriever.configuration
                )
            else:
                configuration["retrieval"] = (
                    type(pipeline.retriever).__name__
                )

            runs.start_run(
                pipeline.conn,
                self.ws,
                self.run_id,
                self.cfg,
                configuration,
                self.question,
            )

    def _extra_configuration(self):
        return {}

    # Verification hooks (overridden by VerifyMixin). With the
    # defaults, generation streams exactly as in Day 10.
    hold_tokens = False

    def _system_prompt(self):
        return self.p.system_prompt

    def _generation_message(self):
        return self.context.message

    def _after_persist(self, recorded):
        pass

    def drive(self) -> Iterator[AnswerEvent]:
        yield from self.retrieve()

        if self.ready_to_generate:
            yield from self.generate()

        yield from self.finalize()

    @property
    def ready_to_generate(self):
        return (
            self.error is None
            and self.context is not None
            and bool(self.context.passages)
        )

    def _ms(self, started):
        return round(
            (self.p.clock() - started) * 1000,
            2,
        )

    def _check_deadline(self):
        if self.cancel_requested.is_set():
            raise _Cancelled()

        if self.p.clock() >= self.deadline:
            raise LLMTimeout(
                "The answer generation deadline passed."
            )

    def _fail(self, code, message):
        if self.error is None:
            self.error = (code, message)

    def _llm_failure(self, exc):
        code = exc.code

        if code not in _LLM_MESSAGES:
            code = "llm_error"

        self._fail(code, _LLM_MESSAGES[code])

    def _step(self, node, status, elapsed=None):
        return AnswerEvent(
            "step",
            self.run_id,
            node=node,
            status=status,
            elapsed_ms=elapsed,
        )

    def _token(self, text):
        if "first_token_ms" not in self.metrics:
            self.metrics["first_token_ms"] = self._ms(
                self.started
            )

        return AnswerEvent(
            "token",
            self.run_id,
            text=text,
            provisional=True,
        )

    def retrieve(self) -> Iterator[AnswerEvent]:
        yield self._step("retrieve", "start")

        started = self.p.clock()

        try:
            self._check_deadline()

            chunks = self.p.retriever.retrieve(
                self.ws,
                self.question,
                top_k=self.limits.top_k,
                index_config_id=self.cfg,
            )

            self.metrics["retrieval_ms"] = self._ms(started)

            self._check_deadline()

            chunks = validate_context_chunks(
                chunks, self.limits.top_k
            )

            self.metrics["retrieved"] = len(chunks)

            evidence_started = self.p.clock()

            try:
                verified = verify_evidence(
                    self.p.conn,
                    self.ws,
                    self.cfg,
                    chunks,
                    top_k=self.limits.top_k,
                )
            finally:
                self.metrics["evidence_ms"] = self._ms(
                    evidence_started
                )

            self._check_deadline()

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
                passage.truncated
                for passage in self.context.passages
            )

            self._check_deadline()

        except _Cancelled:
            self._fail("cancelled", "The request was cancelled.")

        except LLMTimeout as exc:
            self._llm_failure(exc)

        except EvidenceIntegrityError:
            self._fail(
                "evidence_integrity",
                "Retrieved evidence could not be verified.",
            )

        except (RetrievalError, EmbeddingError):
            self._fail(
                "retrieval_failed",
                "The document retrieval operation failed.",
            )

        except Exception:
            self._fail(
                "retrieval_failed",
                "The document retrieval operation failed.",
            )

        self.metrics.setdefault(
            "retrieval_ms", self._ms(started)
        )

        yield self._step(
            "retrieve",
            "end",
            self.metrics["retrieval_ms"],
        )

    def generate(self) -> Iterator[AnswerEvent]:
        if not self.ready_to_generate:
            return

        yield self._step("generate", "start")

        started = self.p.clock()
        stream = None
        iterator = None

        try:
            self._check_deadline()

            if (
                self.p.conn.info.transaction_status
                != pq.TransactionStatus.IDLE
            ):
                raise EvidenceIntegrityError(
                    "Database transaction is still active."
                )

            self.filter = StreamingCitationFilter(
                len(self.context.passages)
            )

            request = LLMRequest(
                self._system_prompt(),
                self._generation_message(),
                self.limits.max_output_tokens,
                self.limits.temperature,
                self.deadline,
            )

            self.metrics["generation_attempted"] = True

            stream = self.p.llm.stream(request)
            iterator = iter(stream)

            for item in iterator:
                self._check_deadline()

                if self.done is not None:
                    raise LLMBadResponse(
                        "Unexpected data after model completion."
                    )

                if isinstance(item, LLMDone):
                    self.done = item
                    continue

                if not isinstance(item, str):
                    raise LLMBadResponse(
                        "Invalid model stream item."
                    )

                text = self.filter.feed(item)

                if text and not self.hold_tokens:
                    yield self._token(text)

            if self.done is None:
                raise LLMBadResponse(
                    "Model stream ended without completion metadata."
                )

            tail = self.filter.finish()

            if tail and not self.hold_tokens:
                yield self._token(tail)

            self._check_deadline()

        except _Cancelled:
            self._fail("cancelled", "The request was cancelled.")

        except EvidenceIntegrityError:
            self._fail(
                "evidence_integrity",
                "Generation requires verified evidence.",
            )

        except LLMError as exc:
            self._llm_failure(exc)

        except Exception:
            self._fail(
                "llm_error",
                _LLM_MESSAGES["llm_error"],
            )

        finally:
            resources = [iterator]

            if stream is not iterator:
                resources.append(stream)

            for resource in resources:
                close = getattr(resource, "close", None)

                if callable(close):
                    try:
                        close()
                    except Exception:
                        self._fail(
                            "llm_error",
                            "Could not close the model stream.",
                        )

            self.metrics["generation_ms"] = self._ms(started)

            if self.done is not None:
                self.metrics["input_tokens"] = self.done.input_tokens
                self.metrics["output_tokens"] = self.done.output_tokens

        yield self._step(
            "generate",
            "end",
            self.metrics["generation_ms"],
        )

    def _call(self):
        if not self.metrics.get("generation_attempted"):
            return None

        return runs.GenerationCall(
            provider=self.p.llm.provider,
            model=self.p.llm.model,
            latency_ms=int(
                self.metrics.get("generation_ms", 0)
            ),
            input_tokens=self.metrics.get("input_tokens"),
            output_tokens=self.metrics.get("output_tokens"),
        )

    def _persist(self, answer, refused):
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
        )

    def _complete(self, answer, refused):
        if self.closed:
            return

        self.metrics["total_ms"] = self._ms(self.started)

        recorded = False

        try:
            if self.p.record_runs:
                try:
                    self._persist(answer, refused)
                    recorded = True

                except Exception:
                    # Never publish success without durable completion.
                    self.error = (
                        "run_persistence_failed",
                        "The generation run could not be recorded.",
                    )

                    # Best-effort failed transition. The running-row
                    # guard prevents duplicate call records.
                    try:
                        self._persist(None, False)
                        recorded = True

                    except Exception:
                        log.warning(
                            "Could not finalize generation run %s",
                            self.run_id,
                        )

        finally:
            self.metrics["run_recorded"] = recorded

            try:
                # Runs while the pipeline lock is still held, so the
                # connection cannot be shared with a new run.
                self._after_persist(recorded)
            except Exception:
                log.warning(
                    "Run telemetry flush failed for %s", self.run_id
                )

            self.closed = True
            self.p._active.release()

    def finalize(self) -> Iterator[AnswerEvent]:
        if self.closed:
            return

        yield self._step("finalize", "start")

        answer = None
        refused = False
        refusal_reason = None
        citations = ()

        if self.error is None:
            try:
                self._check_deadline()

                if not self.context or not self.context.passages:
                    answer = NO_EVIDENCE
                    refused = True
                    refusal_reason = "no_evidence"

                elif self.filter is None or self.done is None:
                    raise LLMBadResponse(
                        "Incomplete model response."
                    )

                elif self.filter.is_sentinel:
                    answer = INSUFFICIENT
                    refused = True
                    refusal_reason = "insufficient_context"

                else:
                    text = self.filter.text

                    if (
                        not text.strip()
                        and not self.filter.invalid
                        and not self.filter.malformed_markers
                    ):
                        raise LLMBadResponse(
                            "Empty model response."
                        )

                    prose = re.sub(r"\[[0-9]+\]", "", text)

                    if (
                        not self.filter.cited
                        or not any(c.isalnum() for c in prose)
                    ):
                        answer = UNCITED
                        refused = True
                        refusal_reason = "uncited_answer"

                    else:
                        answer = text

                        citations = tuple(build_citations(
                            self.context.passages,
                            self.filter.cited,
                        ))

            except _Cancelled:
                self._fail(
                    "cancelled",
                    "The request was cancelled.",
                )

            except LLMError as exc:
                self._llm_failure(exc)

        self._complete(answer, refused)

        yield self._step(
            "finalize",
            "end",
            self.metrics["total_ms"],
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
            citations=citations,
            refused=refused,
            refusal_reason=refusal_reason,
            truncated=bool(
                self.done
                and self.done.finish_reason == "length"
                and not refused
            ),
            invalid_markers=(
                tuple(sorted(self.filter.invalid))
                if self.filter else ()
            ),
            malformed_markers=(
                self.filter.malformed_markers
                if self.filter else 0
            ),
            stats=AnswerStats(**self.metrics),
        )

        yield AnswerEvent(
            "final",
            self.run_id,
            result=self.result,
        )

    def abort(self, code="cancelled"):
        if self.closed:
            return

        self.cancel_requested.set()

        self._fail(
            code,
            "The answer run did not complete.",
        )

        self._complete(None, False)


class AnswerPipeline:
    """One active synchronous answer run per pipeline instance."""

    def __init__(
        self,
        conn,
        retriever: ContextRetriever,
        llm: ChatModel,
        *,
        limits: AnswerLimits | None = None,
        prompt_version: str = DEFAULT_VERSION,
        clock=time.monotonic,
        record_runs: bool = True,
        agentic: AgenticLimits | None = None,
        utility_llm: ChatModel | None = None,
        verify=None,
        judge_llm: ChatModel | None = None,
    ):
        if verify is not None:
            from evalrag_ai.agent.verification import VerifyLimits

            if not isinstance(verify, VerifyLimits):
                raise InvalidQuery("Invalid verification limits.")

            if agentic is None:
                raise InvalidQuery(
                    "Verification requires agentic mode."
                )

        if judge_llm is not None and verify is None:
            raise InvalidQuery(
                "A judge model requires verification."
            )

        if agentic is not None and not isinstance(
            agentic, AgenticLimits
        ):
            raise InvalidQuery("Invalid agentic limits.")

        if limits is not None and not isinstance(
            limits, AnswerLimits
        ):
            raise InvalidQuery("Invalid answer limits.")

        if not isinstance(record_runs, bool):
            raise InvalidQuery("Invalid run recording option.")

        if not callable(getattr(retriever, "retrieve", None)):
            raise InvalidQuery("Invalid context retriever.")

        if not callable(getattr(llm, "stream", None)):
            raise InvalidQuery("Invalid language model.")

        # Validate provider metadata before starting any run.
        runs.GenerationCall(
            llm.provider, llm.model, latency_ms=0
        )

        self.agentic = agentic
        self.verify = verify
        self.utility_llm = utility_llm or llm
        self.judge_llm = judge_llm or self.utility_llm
        self.utility_prompts = {}

        if agentic is not None:
            if not callable(getattr(self.utility_llm, "stream", None)):
                raise InvalidQuery("Invalid utility model.")

            runs.GenerationCall(
                self.utility_llm.provider,
                self.utility_llm.model,
                latency_ms=0,
            )

            names = ["classify", "rewrite", "grade"]

            if verify is not None:
                if not callable(
                    getattr(self.judge_llm, "stream", None)
                ):
                    raise InvalidQuery("Invalid judge model.")

                runs.GenerationCall(
                    self.judge_llm.provider,
                    self.judge_llm.model,
                    latency_ms=0,
                )

                names += ["verify", "regenerate"]

            self.utility_prompts = {
                name: load_prompt(name, prompt_version)
                for name in names
            }

        self.conn = conn
        self.retriever = retriever
        self.llm = llm

        self.limits = limits or AnswerLimits()
        self.prompt_version = prompt_version
        self.system_prompt = load_prompt(
            "generate", prompt_version
        )

        self.clock = clock
        self.record_runs = record_runs
        self._active = threading.Lock()

    def new_run(
        self,
        workspace_id,
        question,
        *,
        index_config_id=None,
        top_k=None,
        request_id=None,
        history=None,
    ):
        if history is not None and self.agentic is None:
            raise InvalidQuery(
                "Conversation history requires agentic mode."
            )

        if not self._active.acquire(blocking=False):
            raise AnswerError(
                "This pipeline already has an active run."
            )

        try:
            if self.agentic is not None:
                from evalrag_ai.agent.agentic import AgenticRun

                return AgenticRun(
                    self,
                    workspace_id,
                    question,
                    index_config_id,
                    top_k,
                    request_id,
                    history=history,
                )

            return _Run(
                self,
                workspace_id,
                question,
                index_config_id,
                top_k,
                request_id,
            )

        except BaseException:
            self._active.release()
            raise

    def stream(
        self,
        workspace_id,
        question,
        **kwargs,
    ) -> Iterator[AnswerEvent]:
        run = self.new_run(
            workspace_id, question, **kwargs
        )

        try:
            yield from run.drive()

        except (GeneratorExit, KeyboardInterrupt):
            run.abort("cancelled")
            raise

        except Exception:
            run.abort("internal_error")

            yield AnswerEvent(
                "error",
                run.run_id,
                code="internal_error",
                message="The answer run could not be completed.",
            )

        finally:
            if not run.closed:
                run.abort("cancelled")

    def answer(
        self,
        workspace_id,
        question,
        **kwargs,
    ) -> AnswerResult:
        with closing(self.stream(
            workspace_id, question, **kwargs
        )) as events:
            for event in events:
                if event.kind == "error":
                    raise AnswerFailed(
                        event.code or "internal_error",
                        event.message or "The answer failed.",
                    )

                if event.kind == "final":
                    if event.result is not None:
                        return event.result

        raise AnswerFailed(
            "internal_error",
            "No final answer was produced.",
        )
