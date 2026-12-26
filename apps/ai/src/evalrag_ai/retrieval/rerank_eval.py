"""Paired evaluation of baseline and reranked retrieval."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from evalrag_ai.retrieval.errors import InvalidQuery
from evalrag_ai.retrieval.hybrid import MODES, Mode
from evalrag_ai.retrieval.hybrid_eval import (
    EvalCase,
    first_relevant_rank,
)
from evalrag_ai.retrieval.rerank import (
    RerankStats,
    RerankingRetriever,
)
from evalrag_ai.retrieval.vector import MAX_TOP_K


@dataclass(frozen=True, slots=True)
class RerankScore:
    label: str
    hit_at_1: float
    hit_at_k: float
    mrr: float
    mean_ms: float
    mean_retrieval_ms: float
    mean_rerank_ms: float
    mean_scoring_ms: float
    total_model_init_ms: float
    model_init_ms_by_case: list[float]
    ranks: list[int | None]


def evaluate_rerank(
    retriever: RerankingRetriever,
    workspace_id: UUID,
    cases: Sequence[EvalCase],
    *,
    k: int = 3,
    mode: Mode = "hybrid",
    pool: int | None = None,
    candidates: int = 50,
    index_config_id: UUID | None = None,
) -> dict[str, RerankScore]:
    if not cases or any(
        not isinstance(case, EvalCase)
        for case in cases
    ):
        raise InvalidQuery(
            "Expected a non-empty sequence of evaluation cases."
        )

    if mode not in MODES:
        raise InvalidQuery("Invalid retrieval mode.")

    for name, value in (
        ("k", k),
        ("candidates", candidates),
        ("pool", pool),
    ):
        if name == "pool" and value is None:
            continue

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 1 <= value <= MAX_TOP_K
        ):
            raise InvalidQuery(
                f"{name} must be an integer between 1 and {MAX_TOP_K}."
            )

    ranks: dict[str, list[int | None]] = {
        "baseline": [],
        "rerank": [],
    }

    timings: dict[str, list[RerankStats]] = {
        "baseline": [],
        "rerank": [],
    }

    for case in cases:
        pair = retriever.compare(
            workspace_id,
            case.question,
            mode=mode,
            top_k=k,
            candidates=candidates,
            pool=pool,
            index_config_id=index_config_id,
        )

        for arm, result in (
            ("baseline", pair.baseline),
            ("rerank", pair.reranked),
        ):
            if case.relevant_document_ids:
                rank = first_relevant_rank(
                    [hit.document_id for hit in result.hits],
                    case.relevant_document_ids,
                )
            else:
                rank = first_relevant_rank(
                    [hit.filename for hit in result.hits],
                    case.relevant,
                )

            ranks[arm].append(rank)
            timings[arm].append(result.stats)

    n = len(cases)
    scores: dict[str, RerankScore] = {}

    for arm in ranks:
        arm_ranks = ranks[arm]
        arm_timings = timings[arm]

        initialization_times = [
            stat.model_init_ms
            for stat in arm_timings
        ]

        scores[arm] = RerankScore(
            label=arm,
            hit_at_1=sum(
                rank == 1 for rank in arm_ranks
            ) / n,
            hit_at_k=sum(
                rank is not None for rank in arm_ranks
            ) / n,
            mrr=sum(
                1 / rank
                for rank in arm_ranks
                if rank is not None
            ) / n,
            mean_ms=round(
                sum(stat.total_ms for stat in arm_timings) / n, 2
            ),
            mean_retrieval_ms=round(
                sum(stat.retrieval_ms for stat in arm_timings) / n, 2
            ),
            mean_rerank_ms=round(
                sum(stat.rerank_ms for stat in arm_timings) / n, 2
            ),
            mean_scoring_ms=round(
                sum(stat.scoring_ms for stat in arm_timings) / n, 2
            ),
            total_model_init_ms=round(
                sum(initialization_times), 2
            ),
            model_init_ms_by_case=initialization_times,
            ranks=arm_ranks,
        )

    return scores


def format_table(
    scores: dict[str, RerankScore],
    k: int,
) -> str:
    lines = [
        f"{'arm':<10}"
        f"{'hit@1':>8}"
        f"{f'hit@{k}':>9}"
        f"{f'MRR@{k}':>9}"
        f"{'mean ms':>10}"
        f"{'retrieval ms':>14}"
        f"{'rerank ms':>12}"
        f"{'score ms':>11}"
        f"{'init total':>12}   ranks"
    ]

    for score in scores.values():
        rank_text = " ".join(
            str(rank) if rank is not None else "-"
            for rank in score.ranks
        )

        lines.append(
            f"{score.label:<10}"
            f"{score.hit_at_1:>8.3f}"
            f"{score.hit_at_k:>9.3f}"
            f"{score.mrr:>9.3f}"
            f"{score.mean_ms:>10.2f}"
            f"{score.mean_retrieval_ms:>14.2f}"
            f"{score.mean_rerank_ms:>12.2f}"
            f"{score.mean_scoring_ms:>11.2f}"
            f"{score.total_model_init_ms:>12.2f}   "
            f"{rank_text}"
        )

    return "\n".join(lines)
