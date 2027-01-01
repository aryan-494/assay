"""The generation loop: sample -> generate -> ground -> filter -> de-duplicate -> critique -> persist, one candidate at a time.

Candidates and logical model calls are capped (params.py); each model call has a token limit and a deadline
clipped to the run deadline. The loop is sequential. Candidate failures are isolated: one bad candidate (malformed
output, fabricated evidence, a blocked prompt) is recorded and the run continues. Only a provider that keeps failing
stops the run, and then retryably, with all progress kept.
"""
from __future__ import annotations

import hashlib
import logging
import random
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import psycopg

from evalrag_ai.agent.structured import StructuredOutputError
from evalrag_ai.core.logging import kv
from evalrag_ai.ingestion.errors import OwnershipLost, StorageError
from evalrag_ai.providers.embeddings import EmbeddingProvider
from evalrag_ai.providers.llm import ChatModel, LLMBadResponse, LLMBlocked, LLMTimeout, LLMUnavailable
from evalrag_ai.retrieval.hybrid import HybridRetriever
from evalrag_ai.storage import ObjectStore
from evalrag_ai.testgen import store
from evalrag_ai.testgen.checks import leaks_answer, question_key, question_problem
from evalrag_ai.testgen.dedup import QuestionIndex
from evalrag_ai.testgen.errors import BudgetExceeded, ProviderFailing, TestgenError
from evalrag_ai.testgen.grounding import GroundingError, PassageRef, ground
from evalrag_ai.testgen.llmcall import Ledger, run_json
from evalrag_ai.testgen.params import CASE_TYPES, TestsetParams
from evalrag_ai.testgen.prompts import load_prompt
from evalrag_ai.testgen.sampling import ChunkRow, document_cap, stratified_order
from evalrag_ai.testgen.schemas import (
    decide_critique, decide_unanswerable_critique, parse_critique, parse_generated, parse_generated_question, parse_support,
    parse_unanswerable_critique,
)
from evalrag_ai.testgen.settings import TestgenSettings

log = logging.getLogger(__name__)
_NS = uuid.UUID("6f1c2a50-5a0d-4e5b-9d3e-0a7e7a11d014")  # fixed namespace for deterministic case ids
GENERATION_VERSION = 1

_GEN_PROMPT = {"single_hop": "gen_single", "multi_hop": "gen_multi"}


@dataclass(slots=True)
class Runtime:
    conn: psycopg.Connection
    params: TestsetParams
    job_id: UUID
    worker_id: str
    generator: ChatModel
    critic: ChatModel
    embedder: EmbeddingProvider
    store: ObjectStore
    settings: TestgenSettings
    checkpoint: Callable[[], None]
    clock: Callable[[], float] = time.monotonic


@dataclass(slots=True)
class Summary:
    stop_reason: str = "target_reached"
    accepted: dict[str, int] = field(default_factory=lambda: dict.fromkeys(CASE_TYPES, 0))
    total_by_type: dict[str, int] = field(default_factory=lambda: dict.fromkeys(CASE_TYPES, 0))
    rejected: dict[str, int] = field(default_factory=dict)
    skipped_provider: int = 0
    model_calls: int = 0
    calls_by_purpose: dict[str, int] = field(default_factory=dict)
    embedding_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def text(self, target: int) -> str:
        have = sum(self.total_by_type.values())
        rej = ", ".join(f"{k}={v}" for k, v in sorted(self.rejected.items(), key=lambda kv: -kv[1])[:6]) or "none"
        by = "/".join(f"{self.total_by_type[t]}" for t in CASE_TYPES)
        return f"summary: {have}/{target} cases (single/multi/unanswerable {by}); stop={self.stop_reason}; new={sum(self.accepted.values())}; calls={self.model_calls}; rejected: {rej}"[:1000]


@dataclass(slots=True)
class _Outcome:
    rejected: str | None = None
    accepted: bool = False


def candidate_key(case_type: str, chunk_ids: list[UUID], prompt_version: str) -> str:
    return hashlib.sha256(f"testgen/1|{case_type}|{','.join(map(str, chunk_ids))}|{prompt_version}".encode()).hexdigest()


class TestsetGenerator:
    __test__ = False

    def __init__(self, rt: Runtime) -> None:
        self.rt = rt
        self.p = rt.params
        self.ws = rt.params.workspace_id
        self.texts = store.DocTexts(rt.store)
        self.summary = Summary()
        self._consecutive_provider_failures = 0

    # ------------------------------------------------------------------ run

    def run(self) -> Summary:
        rt, p = self.rt, self.p
        ds = store.load_dataset(rt.conn, self.ws, p.dataset_id)
        store.check_recipe(rt.conn, self.ws, p.index_config_id, rt.embedder.model_key)
        self.corpus_start = store.corpus_version(rt.conn, self.ws)
        existing = store.existing_state(rt.conn, self.ws, p.dataset_id)
        self.docs = store.documents_for_recipe(rt.conn, self.ws, p.index_config_id)
        if not self.docs:
            raise TestgenError("The corpus has no ready documents for this index recipe.")
        rows = [r for r in store.eligible_chunks(rt.conn, self.ws, p.index_config_id, p.min_passage_chars, p.max_passage_chars) if r.document_id in self.docs]
        if not rows:
            raise TestgenError("No passages of a usable length exist for this index recipe.")
        self.rows_by_id = {r.chunk_id: r for r in rows}
        self.doc_cap = document_cap(p.target, len({r.document_id for r in rows}), p.max_doc_share)
        self.ledger = Ledger(rt.conn, self.ws, self.rt.job_id, p.max_llm_calls, rt.clock() + p.max_runtime_seconds, worker_id=rt.worker_id)
        self.index = QuestionIndex(rt.embedder, p.dedup.semantic_threshold)
        for q in existing.questions:
            self.index.add(q, self.index.embed(rt.conn, self.ws, q))
        self.decided = set(existing.decided)
        self.summary.total_by_type = {t: existing.by_type.get(t, 0) for t in CASE_TYPES}
        self.doc_counts = dict(existing.by_doc)
        self.retriever = HybridRetriever(rt.conn, rt.embedder if p.retrieval.mode != "fts" else None)

        need = {t: p.quotas[t] - self.summary.total_by_type[t] for t in CASE_TYPES}
        order = {t: iter(stratified_order(rows, random.Random(f"{p.seed}:{t}"))) for t in CASE_TYPES}
        log.info("testgen start " + kv(job=rt.job_id, dataset=p.dataset_id, need=need, docs=len({r.document_id for r in rows}), chunks=len(rows), doc_cap=self.doc_cap, decided=len(self.decided)))
        try:
            self._loop(need, order)
        except BudgetExceeded as stop:
            self.summary.stop_reason = {"model_calls": "model_call_budget", "runtime": "runtime_budget"}.get(stop.what, stop.what)
        finally:
            self._finish_accounting()
        return self.summary

    def _finish_accounting(self) -> None:
        s, ledger = self.summary, self.ledger
        s.model_calls, s.calls_by_purpose = ledger.session_calls, dict(ledger.by_purpose)
        s.input_tokens, s.output_tokens, s.embedding_calls = ledger.input_tokens, ledger.output_tokens, self.index.embedding_calls

    def _loop(self, need: dict[str, int], order: dict[str, Any]) -> None:
        active = [t for t in CASE_TYPES if need[t] > 0]
        while active:
            progressed = False
            for t in list(active):
                if self.summary.total_by_type[t] >= self.p.quotas[t]:
                    active.remove(t)
                    continue
                anchor = self._next_anchor(t, order[t])
                if anchor is None:
                    active.remove(t)
                    continue
                if len(self.decided) >= self.p.max_candidates:
                    self.summary.stop_reason = "max_candidates"
                    return
                self.rt.checkpoint()
                progressed = True
                self._candidate(t, anchor)
            if not progressed:
                break
        done = all(self.summary.total_by_type[t] >= self.p.quotas[t] for t in CASE_TYPES)
        self.summary.stop_reason = "target_reached" if done else "candidates_exhausted"

    def _next_anchor(self, case_type: str, it) -> ChunkRow | None:
        for row in it:
            if self.doc_counts.get(str(row.document_id), 0) >= self.doc_cap:
                continue
            if candidate_key(case_type, [row.chunk_id], self.p.prompt_version) in self.decided:
                continue
            return row
        return None

    # ------------------------------------------------------------------ one candidate

    def _candidate(self, case_type: str, anchor: ChunkRow) -> None:
        key = candidate_key(case_type, [anchor.chunk_id], self.p.prompt_version)
        try:
            outcome = self._process(case_type, anchor, key)
            self._consecutive_provider_failures = 0
        except (LLMUnavailable, LLMTimeout):
            self._consecutive_provider_failures += 1
            self.summary.skipped_provider += 1
            log.warning("model provider failed for a candidate " + kv(consecutive=self._consecutive_provider_failures))
            if self._consecutive_provider_failures >= self.rt.settings.testgen_max_consecutive_provider_failures:
                raise ProviderFailing("The model provider failed repeatedly; progress is saved and the job will be retried.") from None
            return  # not recorded as decided: a later attempt may succeed with this candidate
        if outcome.rejected is not None:
            self._reject(case_type, key, outcome.rejected)

    def _reject(self, case_type: str, key: str, reason: str) -> None:
        store.persist_attempt(self.rt.conn, self.ws, self.p.dataset_id, self.rt.job_id, key, case_type, reason, worker_id=self.rt.worker_id)
        self.summary.rejected[reason] = self.summary.rejected.get(reason, 0) + 1
        self.decided.add(key)

    def _call(self, role: str, purpose: str, prompt: str, payload: dict, parser) -> Any:
        s = self.rt.settings
        generating = role == "generator"
        return run_json(
            self.rt.generator if generating else self.rt.critic, self.ledger, purpose, load_prompt(prompt, self.p.prompt_version), payload, parser,
            max_tokens=s.testgen_max_output_tokens if generating else s.testgen_critic_max_output_tokens,
            temperature=s.testgen_temperature if generating else 0.0, repairs=self.p.repair_attempts,
            call_deadline_seconds=s.testgen_call_deadline_seconds, checkpoint=self.rt.checkpoint,
        )

    def _process(self, case_type: str, anchor: ChunkRow, key: str) -> _Outcome:
        try:
            if case_type == "unanswerable":
                return self._unanswerable(anchor, key)
            return self._answerable(case_type, anchor, key)
        except StructuredOutputError as exc:
            return _Outcome(rejected="malformed_" + ("critic" if self._stage == "critic" else "model_output"))
        except LLMBlocked:
            return _Outcome(rejected="llm_blocked")
        except LLMBadResponse:
            return _Outcome(rejected="llm_bad_response")

    _stage = "generate"

    def _passages(self, case_type: str, anchor: ChunkRow) -> tuple[list[PassageRef], list[UUID]] | str:
        ids = [anchor.chunk_id]
        if case_type == "multi_hop":
            rng = random.Random(f"{self.p.seed}:partner:{anchor.chunk_id}")
            near = [
                (r, sim) for r, sim in store.nearest_chunks(self.rt.conn, self.ws, self.p.index_config_id, anchor, self.p.neighbors * 3, self.p.min_passage_chars, self.p.max_passage_chars)
                if r.document_id in self.docs and sim < 0.98  # a near-copy of the anchor adds no second hop
            ][: self.p.neighbors]
            if not near:
                return "no_partner_passage"
            ids.append(rng.choice(near)[0].chunk_id)
            rng.shuffle(ids)
        passages = store.fetch_passages(self.rt.conn, self.ws, self.p.index_config_id, ids)
        if passages is None or any(p.document_id not in self.docs for p in passages):
            return "source_changed"
        return passages, ids

    def _doc_texts(self, passages: list[PassageRef]) -> dict[UUID, str]:
        return {d: self.texts.get(self.docs[d]) for d in {p.document_id for p in passages}}

    def _answerable(self, case_type: str, anchor: ChunkRow, key: str) -> _Outcome:
        self._stage = "generate"
        got = self._passages(case_type, anchor)
        if isinstance(got, str):
            return _Outcome(rejected=got)
        passages, ids = got
        try:
            texts = self._doc_texts(passages)
        except UnicodeDecodeError:
            return _Outcome(rejected="source_mismatch")
        view = [{"n": p.n, "text": p.text} for p in passages]
        case = self._call("generator", "testgen", _GEN_PROMPT[case_type], {"passages": view}, lambda t: parse_generated(t, len(passages)))
        problem = question_problem(case.question) or ("question_leaks_answer" if leaks_answer(case.question, case.reference_answer) else None)
        if problem:
            return _Outcome(rejected=problem)
        try:
            spans = ground(case, case_type, passages, texts)
        except GroundingError as exc:
            return _Outcome(rejected=exc.reason)
        vector = self.index.embed(self.rt.conn, self.ws, case.question)
        dup = self.index.check(case.question, vector)
        if dup.duplicate:
            return _Outcome(rejected=dup.reason)
        self._stage = "critic"
        critique = self._call(
            "critic", "judge", "critic",
            {"case_type": case_type, "question": case.question, "reference_answer": case.reference_answer, "passages": view,
             "evidence": [{"passage": q.passage, "quote": q.quote} for q in case.evidence]},
            parse_critique,
        )
        verdict = decide_critique(case_type, critique)
        if verdict:
            return _Outcome(rejected=verdict)
        meta = {"critic": critique.as_json(), "support": None, "retrieval": None}
        return self._persist(case_type, anchor, key, ids, case.question, case.reference_answer, spans, vector, dup, meta)

    def _unanswerable(self, anchor: ChunkRow, key: str) -> _Outcome:
        self._stage = "generate"
        got = self._passages("unanswerable", anchor)
        if isinstance(got, str):
            return _Outcome(rejected=got)
        passages, ids = got
        question = self._call("generator", "testgen", "gen_unanswerable", {"passages": [{"n": 1, "text": passages[0].text}]}, parse_generated_question)
        problem = question_problem(question)
        if problem:
            return _Outcome(rejected=problem)
        vector = self.index.embed(self.rt.conn, self.ws, question)
        dup = self.index.check(question, vector)
        if dup.duplicate:
            return _Outcome(rejected=dup.reason)

        # Retrieval supplies the best candidate evidence; the judge decides. A low score alone never accepts a question.
        res = self.retriever.retrieve(self.ws, question, mode=self.p.retrieval.mode, top_k=self.p.retrieval.top_k, index_config_id=self.p.index_config_id)
        shown = [(h.chunk_id, h.content[: self.p.max_passage_chars]) for h in res.hits]
        if anchor.chunk_id not in {c for c, _ in shown}:
            shown.append((anchor.chunk_id, passages[0].text[: self.p.max_passage_chars]))  # the topic passage is always judged too
        view = [{"n": i, "text": t} for i, (_, t) in enumerate(shown, start=1)]
        self._stage = "critic"
        support = self._call("critic", "judge", "support", {"question": question, "passages": view}, lambda t: parse_support(t, len(view)))
        if support.sufficient:
            return _Outcome(rejected="answerable_from_corpus")
        critique = self._call(
            "critic", "judge", "critic_unanswerable",
            {"question": question, "topic_passage": passages[0].text, "retrieved": view}, parse_unanswerable_critique,
        )
        verdict = decide_unanswerable_critique(critique)
        if verdict:
            return _Outcome(rejected=verdict)
        meta = {
            "critic": critique.as_json(), "support": support.as_json(),
            "retrieval": {"mode": self.p.retrieval.mode, "topK": self.p.retrieval.top_k, "returned": len(res.hits), "scores": [round(h.score, 4) for h in res.hits[:5]], "informationalOnly": True},
        }
        return self._persist("unanswerable", anchor, key, ids, question, None, [], vector, dup, meta)

    # ------------------------------------------------------------------ persistence

    def _persist(self, case_type, anchor, key, chunk_ids, question, answer, spans, vector, dup, meta) -> _Outcome:
        rt, p = self.rt, self.p
        qkey = question_key(question)
        case_id = uuid.uuid5(_NS, f"{p.dataset_id}:{key}")
        generation = {
            "version": GENERATION_VERSION, "jobId": str(rt.job_id), "candidateKey": key, "questionKey": qkey,
            "promptVersion": p.prompt_version, "generator": {"provider": rt.generator.provider, "model": rt.generator.model},
            "critic": meta["critic"], "criticModel": {"provider": rt.critic.provider, "model": rt.critic.model},
            "support": meta["support"], "retrieval": meta["retrieval"],
            "anchorDocumentId": str(anchor.document_id), "anchorChunkId": str(anchor.chunk_id), "chunkIds": [str(c) for c in chunk_ids],
            "indexConfigId": str(p.index_config_id), "corpusVersionStart": self.corpus_start,
            "corpusVersionAtPersist": store.corpus_version(rt.conn, self.ws),
            "dedup": {"threshold": p.dedup.semantic_threshold, "nearestSimilarity": dup.nearest_similarity, "embeddingModel": rt.embedder.model_key},
            "generatedAt": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        rt.checkpoint()  # last chance to stop before writing
        try:
            store.persist_case(
                rt.conn, ws=self.ws, dataset_id=p.dataset_id, job_id=rt.job_id, worker_id=rt.worker_id, case_id=case_id, key=key,
                case_type=case_type, question=question, answer=answer, spans=spans, docs=self.docs, quota=p.quotas[case_type],
                doc_cap=self.doc_cap, anchor_doc=anchor.document_id, generation=generation,
            )
        except store.CaseNotPersisted as exc:
            return _Outcome(rejected=exc.reason)
        self.index.add(question, vector)
        self.decided.add(key)
        self.summary.accepted[case_type] += 1
        self.summary.total_by_type[case_type] += 1
        d = str(anchor.document_id)
        self.doc_counts[d] = self.doc_counts.get(d, 0) + 1
        return _Outcome(accepted=True)
