"""Adapters for existing retrieval and reranking implementations."""

from __future__ import annotations

import math
from collections.abc import Callable
from uuid import UUID

from evalrag_ai.agent.errors import EvidenceIntegrityError
from evalrag_ai.agent.limits import MAX_GENERATION_TOP_K
from evalrag_ai.agent.types import ContextChunk
from evalrag_ai.retrieval.errors import InvalidQuery
from evalrag_ai.retrieval.hybrid_types import RetrievedChunk
from evalrag_ai.retrieval.vector import MAX_TOP_K


def _integer(value, minimum, maximum, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise InvalidQuery(f"Invalid {name}.")


def _options(mode, candidates):
    if mode not in ("vector", "fts", "hybrid"):
        raise InvalidQuery("Invalid retrieval mode.")

    _integer(candidates, 1, MAX_TOP_K, "candidate count")


def _score(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
    ):
        return False

    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validate_context_chunks(
    chunks: object,
    top_k: int,
) -> list[ContextChunk]:
    _integer(top_k, 1, MAX_GENERATION_TOP_K, "top_k")

    if not isinstance(chunks, list) or len(chunks) > top_k:
        raise EvidenceIntegrityError(
            "The retriever returned an invalid evidence list."
        )

    ids = set()

    for rank, chunk in enumerate(chunks, 1):
        if not isinstance(chunk, ContextChunk):
            raise EvidenceIntegrityError(
                "The retriever returned an invalid passage."
            )

        if (
            not isinstance(chunk.chunk_id, UUID)
            or not isinstance(chunk.document_id, UUID)
            or not isinstance(chunk.content, str)
            or not isinstance(chunk.filename, str)
            or isinstance(chunk.retrieval_rank, bool)
            or not isinstance(chunk.retrieval_rank, int)
            or chunk.retrieval_rank != rank
            or not _score(chunk.score)
        ):
            raise EvidenceIntegrityError(
                "Invalid retrieved passage metadata."
            )

        for value in (
            chunk.ordinal,
            chunk.char_start,
            chunk.char_end,
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise EvidenceIntegrityError(
                    "Invalid retrieved passage offsets."
                )

        if chunk.char_end < chunk.char_start:
            raise EvidenceIntegrityError(
                "Invalid retrieved passage offsets."
            )

        for page in (chunk.page_start, chunk.page_end):
            if page is not None and (
                isinstance(page, bool)
                or not isinstance(page, int)
                or page < 0
            ):
                raise EvidenceIntegrityError(
                    "Invalid retrieved passage page."
                )

        if (
            chunk.page_start is not None
            and chunk.page_end is not None
            and chunk.page_end < chunk.page_start
        ):
            raise EvidenceIntegrityError(
                "Invalid retrieved passage page range."
            )

        if chunk.rerank_score is not None and not _score(
            chunk.rerank_score
        ):
            raise EvidenceIntegrityError(
                "Invalid reranker score."
            )

        if chunk.original_rank is not None and (
            isinstance(chunk.original_rank, bool)
            or not isinstance(chunk.original_rank, int)
            or not 1 <= chunk.original_rank <= MAX_TOP_K
        ):
            raise EvidenceIntegrityError(
                "Invalid original retrieval rank."
            )

        if chunk.chunk_id in ids:
            raise EvidenceIntegrityError(
                "Duplicate retrieved passage."
            )

        ids.add(chunk.chunk_id)

    return chunks


def _convert(
    hit: RetrievedChunk,
    *,
    rank: int,
    original_rank: int | None = None,
    rerank_score: float | None = None,
) -> ContextChunk:
    return ContextChunk(
        chunk_id=hit.chunk_id,
        document_id=hit.document_id,
        filename=hit.filename,
        ordinal=hit.ordinal,
        content=hit.content,
        page_start=hit.page_start,
        page_end=hit.page_end,
        char_start=hit.char_start,
        char_end=hit.char_end,
        score=hit.score,
        retrieval_rank=rank,
        original_rank=original_rank,
        rerank_score=rerank_score,
    )


class HybridContextRetriever:
    def __init__(
        self,
        hybrid,
        *,
        mode: str = "hybrid",
        candidates: int = 50,
    ) -> None:
        _options(mode, candidates)

        self._hybrid = hybrid
        self._mode = mode
        self._candidates = candidates

    @property
    def configuration(self) -> dict:
        return {
            "mode": self._mode,
            "candidates": self._candidates,
            "rerank": False,
        }

    def retrieve(
        self,
        workspace_id,
        question,
        *,
        top_k,
        index_config_id,
    ):
        _integer(top_k, 1, MAX_GENERATION_TOP_K, "top_k")

        result = self._hybrid.retrieve(
            workspace_id,
            question,
            mode=self._mode,
            top_k=top_k,
            candidates=max(self._candidates, top_k),
            index_config_id=index_config_id,
        )

        chunks = [
            _convert(hit, rank=hit.rank)
            for hit in result.hits
        ]

        return validate_context_chunks(chunks, top_k)


class RerankContextRetriever:
    def __init__(
        self,
        retriever,
        *,
        mode: str = "hybrid",
        candidates: int = 50,
        pool: int = 50,
    ) -> None:
        _options(mode, candidates)
        _integer(pool, 1, MAX_TOP_K, "reranking pool")

        self._retriever = retriever
        self._mode = mode
        self._candidates = candidates
        self._pool = pool

    @property
    def configuration(self) -> dict:
        return {
            "mode": self._mode,
            "candidates": self._candidates,
            "pool": self._pool,
            "rerank": True,
        }

    def retrieve(
        self,
        workspace_id,
        question,
        *,
        top_k,
        index_config_id,
    ):
        _integer(top_k, 1, MAX_GENERATION_TOP_K, "top_k")

        result = self._retriever.retrieve(
            workspace_id,
            question,
            mode=self._mode,
            top_k=top_k,
            candidates=max(self._candidates, top_k),
            pool=self._pool,
            index_config_id=index_config_id,
            rerank=True,
        )

        if not result.stats.reranked:
            raise EvidenceIntegrityError(
                "The requested reranking was not performed."
            )

        chunks = []

        for hit in result.hits:
            if hit.rerank_score is None:
                raise EvidenceIntegrityError(
                    "Reranking returned an unscored result."
                )

            chunks.append(_convert(
                hit.chunk,
                rank=hit.rank,
                original_rank=hit.hybrid_rank,
                rerank_score=hit.rerank_score,
            ))

        return validate_context_chunks(chunks, top_k)


class CallableRetriever:
    """Inject an internal retrieval implementation or test double."""

    def __init__(self, function: Callable) -> None:
        if not callable(function):
            raise InvalidQuery("Invalid retriever.")

        self._function = function

    def retrieve(
        self,
        workspace_id,
        question,
        *,
        top_k,
        index_config_id,
    ):
        _integer(top_k, 1, MAX_GENERATION_TOP_K, "top_k")

        result = self._function(
            workspace_id,
            question,
            top_k=top_k,
            index_config_id=index_config_id,
        )

        return validate_context_chunks(result, top_k)
