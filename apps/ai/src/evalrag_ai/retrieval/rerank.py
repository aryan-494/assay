"""Day 9: re-order retrieval results with a second, slower model (a reranker).

The reranker needs the WHOLE candidate pool, not just the final top_k, so `RerankingRetriever` asks `HybridRetriever` for `pool`
results (a wider top_k), scores all of them, sorts, and only then cuts to the caller's `top_k`. `HybridRetriever` itself is unchanged.
No silent fallback: if the reranker fails the call raises `RerankError`; the caller decides whether to show un-reranked results.
"""
from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable
from uuid import UUID

from evalrag_ai.retrieval.errors import InvalidQuery, RetrievalError
from evalrag_ai.retrieval.fts import MAX_QUERY_CHARS
from evalrag_ai.retrieval.hybrid import MODES, HybridRetriever, Mode
from evalrag_ai.retrieval.hybrid_types import HybridResult, HybridStats, RetrievedChunk
from evalrag_ai.retrieval.vector import MAX_TOP_K

DEFAULT_POOL = 50
MAX_PASSAGE_CHARS = 2_000


class RerankError(RetrievalError):
    """The reranker is missing, failed to load, failed while scoring, or returned unusable scores."""


@runtime_checkable
class Reranker(Protocol):
    name: str  # short provider name, e.g. 'cross-encoder'
    model_id: str  # recorded in stats so results are traceable

    def score(self, query: str, passages: Sequence[str]) -> Sequence[float]:
        """One relevance score per passage, same order, higher = more relevant. Must be pure with respect to the database."""


@dataclass(frozen=True, slots=True)
class RerankedChunk:
    rank: int  # final position, 1 = best
    chunk: RetrievedChunk  # the Day 8 result, untouched (its own .rank is the hybrid position)
    hybrid_rank: int  # position before reranking (pool position)
    rerank_score: float | None  # None when rerank was off
    rank_delta: int  # hybrid_rank - rank; positive = moved up

    @property
    def filename(self) -> str:
        return self.chunk.filename

    @property
    def document_id(self) -> UUID:
        return self.chunk.document_id

    @property
    def hybrid_score(self) -> float:
        return self.chunk.score


@dataclass(frozen=True, slots=True)
class RerankStats:
    reranked: bool
    model: str | None
    mode: str
    top_k: int
    pool_requested: int
    pool_received: int  # how many candidates were available to rerank
    scored: int
    truncated_passages: int  # passages cut to MAX_PASSAGE_CHARS before scoring
    moved: int  # returned results whose position differs from their pool position
    retrieval_ms: float
    rerank_ms: float
    total_ms: float
    hybrid: HybridStats
    pool_configured: int = DEFAULT_POOL
    max_passage_chars: int = MAX_PASSAGE_CHARS
    model_init_ms: float = 0.0
    scoring_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class RerankResult:
    hits: list[RerankedChunk]
    stats: RerankStats


@dataclass(frozen=True, slots=True)
class RerankPair:
    baseline: RerankResult
    reranked: RerankResult


def validate_scores(scores: object, expected: int) -> list[float]:
    """Accept only one finite numeric score per passage."""
    if not isinstance(scores, Sequence) or isinstance(
        scores, (str, bytes, bytearray)
    ):
        raise RerankError("The reranker must return a sequence of scores.")

    if len(scores) != expected:
        raise RerankError(
            f"The reranker returned {len(scores)} scores for {expected} passages."
        )

    result = []

    for value in scores:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RerankError("The reranker returned a non-numeric score.")

        try:
            number = float(value)
        except (OverflowError, ValueError, TypeError):
            raise RerankError("The reranker returned an invalid score.") from None

        if not math.isfinite(number):
            raise RerankError("The reranker returned a non-finite score.")

        result.append(number)

    return result


def _positive_int(value, name, maximum=None):
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 1
        or (maximum is not None and value > maximum)
    ):
        if maximum is None:
            raise InvalidQuery(f"{name} must be a positive integer.")

        raise InvalidQuery(
            f"{name} must be an integer between 1 and {maximum}."
        )

    return value


class RerankingRetriever:
    def __init__(self, hybrid: HybridRetriever, reranker: Reranker | None = None, *, pool: int = DEFAULT_POOL, max_passage_chars: int = MAX_PASSAGE_CHARS) -> None:
        pool = _positive_int(pool, "pool", MAX_TOP_K)
        max_passage_chars = _positive_int(max_passage_chars, "max_passage_chars")
        self._hybrid, self._reranker, self._pool, self._max_chars = hybrid, reranker, pool, max_passage_chars

    def _validate_request(
        self, question, mode, top_k, candidates, pool, rerank
    ):
        if mode not in MODES:
            raise InvalidQuery("Invalid retrieval mode.")

        if not isinstance(question, str) or chr(0) in question:
            raise InvalidQuery("The question must be valid text.")

        question = question.strip()

        if not question or len(question) > MAX_QUERY_CHARS:
            raise InvalidQuery("Invalid question length.")

        top_k = _positive_int(top_k, "top_k", MAX_TOP_K)
        candidates = _positive_int(candidates, "candidates", MAX_TOP_K)

        pool_req = self._pool if pool is None else pool
        pool_req = _positive_int(pool_req, "pool", MAX_TOP_K)

        if not isinstance(rerank, bool):
            raise InvalidQuery("rerank must be a boolean.")

        model_id = None

        if rerank:
            if self._reranker is None:
                raise InvalidQuery("Reranking requires a reranker.")

            try:
                name = self._reranker.name
                model_id = self._reranker.model_id
                scorer = self._reranker.score
            except Exception:
                raise RerankError("Invalid reranker provider contract.") from None

            if (
                not isinstance(name, str)
                or not name.strip()
                or not isinstance(model_id, str)
                or not model_id.strip()
                or not callable(scorer)
            ):
                raise RerankError("Invalid reranker provider contract.")

        return question, top_k, candidates, pool_req, model_id

    def retrieve(
        self,
        workspace_id: UUID,
        question: str,
        *,
        mode: Mode = "hybrid",
        top_k: int = 5,
        candidates: int = 50,
        pool: int | None = None,
        index_config_id: UUID | None = None,
        rerank: bool = False,
    ) -> RerankResult:
        question, top_k, candidates, pool_req, model_id = (
            self._validate_request(
                question, mode, top_k, candidates, pool, rerank
            )
        )

        started = time.perf_counter()

        if not rerank:
            res = self._hybrid.retrieve(
                workspace_id,
                question,
                mode=mode,
                top_k=top_k,
                candidates=candidates,
                index_config_id=index_config_id,
            )

            return self._baseline_result(
                res, mode, top_k, pool_req, top_k, started
            )

        res, wanted = self._fetch_pool(
            workspace_id,
            question,
            mode,
            top_k,
            candidates,
            pool_req,
            index_config_id,
        )

        return self._rerank_pool(
            res, question, mode, top_k,
            pool_req, wanted, model_id, started,
        )

    def compare(
        self,
        workspace_id: UUID,
        question: str,
        *,
        mode: Mode = "hybrid",
        top_k: int = 5,
        candidates: int = 50,
        pool: int | None = None,
        index_config_id: UUID | None = None,
    ) -> RerankPair:
        """Compare both rankings using one shared retrieval operation."""
        question, top_k, candidates, pool_req, model_id = (
            self._validate_request(
                question, mode, top_k, candidates, pool, True
            )
        )

        started = time.perf_counter()

        res, wanted = self._fetch_pool(
            workspace_id,
            question,
            mode,
            top_k,
            candidates,
            pool_req,
            index_config_id,
        )

        baseline = self._baseline_result(
            res, mode, top_k, pool_req, wanted, started
        )

        reranked = self._rerank_pool(
            res, question, mode, top_k,
            pool_req, wanted, model_id, started,
        )

        return RerankPair(baseline, reranked)

    def _fetch_pool(
        self, workspace_id, question, mode, top_k,
        candidates, pool_req, index_config_id,
    ):
        wanted = max(pool_req, top_k)

        res = self._hybrid.retrieve(
            workspace_id,
            question,
            mode=mode,
            top_k=wanted,
            candidates=max(candidates, wanted),
            index_config_id=index_config_id,
        )

        return res, wanted

    def _baseline_result(
        self,
        res: HybridResult,
        mode,
        top_k,
        pool_req,
        wanted,
        started,
    ) -> RerankResult:
        hits = [
            RerankedChunk(h.rank, h, h.rank, None, 0)
            for h in res.hits[:top_k]
        ]

        stats = RerankStats(
            reranked=False,
            model=None,
            mode=mode,
            top_k=top_k,
            pool_requested=wanted,
            pool_received=len(res.hits),
            scored=0,
            truncated_passages=0,
            moved=0,
            retrieval_ms=res.stats.elapsed_ms,
            rerank_ms=0.0,
            total_ms=round(
                (time.perf_counter() - started) * 1000, 2
            ),
            hybrid=res.stats,
            pool_configured=pool_req,
            max_passage_chars=self._max_chars,
        )

        return RerankResult(hits, stats)

    def _rerank_pool(
        self,
        res: HybridResult,
        question,
        mode,
        top_k,
        pool_req,
        wanted,
        model_id,
        started,
    ) -> RerankResult:
        stage_started = time.perf_counter()

        pool_hits = res.hits
        passages = [
            hit.content[:self._max_chars]
            for hit in pool_hits
        ]

        truncated = sum(
            len(hit.content) > self._max_chars
            for hit in pool_hits
        )

        model_init_ms = 0.0
        scoring_ms = 0.0
        scores = []

        if passages:
            model_init_ms = self._prepare()

            score_started = time.perf_counter()
            scores = self._score(question, passages)

            scoring_ms = round(
                (time.perf_counter() - score_started) * 1000,
                2,
            )

        order = sorted(
            range(len(pool_hits)),
            key=lambda i: (-scores[i], i),
        )[:top_k]

        hits = [
            RerankedChunk(
                rank=position,
                chunk=pool_hits[i],
                hybrid_rank=pool_hits[i].rank,
                rerank_score=scores[i],
                rank_delta=pool_hits[i].rank - position,
            )
            for position, i in enumerate(order, start=1)
        ]

        rerank_ms = round(
            (time.perf_counter() - stage_started) * 1000,
            2,
        )

        total_ms = round(
            (time.perf_counter() - started) * 1000,
            2,
        )

        stats = RerankStats(
            reranked=True,
            model=model_id,
            mode=mode,
            top_k=top_k,
            pool_requested=wanted,
            pool_received=len(pool_hits),
            scored=len(scores),
            truncated_passages=truncated,
            moved=sum(hit.rank_delta != 0 for hit in hits),
            retrieval_ms=res.stats.elapsed_ms,
            rerank_ms=rerank_ms,
            total_ms=total_ms,
            hybrid=res.stats,
            pool_configured=pool_req,
            max_passage_chars=self._max_chars,
            model_init_ms=model_init_ms,
            scoring_ms=scoring_ms,
        )

        return RerankResult(hits, stats)

    def _prepare(self) -> float:
        """Optional provider initialization contract, returning milliseconds."""
        try:
            prepare = getattr(self._reranker, "prepare", None)

            if prepare is None:
                return 0.0

            if not callable(prepare):
                raise RerankError("Invalid reranker preparation contract.")

            elapsed = validate_scores([prepare()], 1)[0]

            if elapsed < 0:
                raise RerankError("Invalid model initialization timing.")

            return round(elapsed, 2)

        except RerankError:
            raise

        except Exception as exc:
            raise RerankError(
                f"Reranker initialization failed ({type(exc).__name__})."
            ) from None

    def _score(self, question: str, passages: list[str]) -> list[float]:
        try:
            raw = self._reranker.score(question, passages)
            return validate_scores(raw, len(passages))
        except RerankError:
            raise
        except Exception as exc:
            raise RerankError(
                f"The reranker failed ({type(exc).__name__})."
            ) from None
