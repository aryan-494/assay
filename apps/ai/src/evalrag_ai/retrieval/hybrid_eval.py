"""Read-only comparison of vector, keyword and hybrid retrieval."""
from __future__ import annotations

import json
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass
from typing import TypeVar
from uuid import UUID

from evalrag_ai.retrieval.errors import InvalidQuery
from evalrag_ai.retrieval.hybrid import MODES, HybridRetriever
from evalrag_ai.retrieval.vector import MAX_TOP_K

T = TypeVar("T", bound=Hashable)

@dataclass(frozen=True, slots=True)
class EvalCase:
    question: str
    relevant: frozenset[str] = frozenset()
    relevant_document_ids: frozenset[UUID] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.question, str) or not self.question.strip():
            raise ValueError("Evaluation question must be non-empty.")

        if bool(self.relevant) == bool(self.relevant_document_ids):
            raise ValueError(
                "Provide either relevant filenames or document IDs."
            )

        if any(
            not isinstance(name, str) or not name.strip()
            for name in self.relevant
        ):
            raise ValueError("Relevant filenames must be non-empty strings.")

        if any(
            not isinstance(doc_id, UUID)
            for doc_id in self.relevant_document_ids
        ):
            raise ValueError("Relevant document IDs must be UUIDs.")

@dataclass(frozen=True, slots=True)
class ModeScore:
    mode: str
    hit_at_1: float
    hit_at_k: float
    mrr: float
    ranks: list[int | None]
    mean_elapsed_ms: float

def first_relevant_rank(
    values: Sequence[T],
    relevant: Iterable[T],
) -> int | None:
    relevant_set = set(relevant)

    for rank, value in enumerate(values, start=1):
        if value in relevant_set:
            return rank

    return None

def evaluate(
    retriever: HybridRetriever,
    workspace_id: UUID,
    cases: Sequence[EvalCase],
    *,
    index_config_id: UUID | None = None,
    k: int = 3,
    candidates: int = 50,
    modes: Sequence[str] = ("vector", "fts", "hybrid"),
) -> dict[str, ModeScore]:
    if not cases:
        raise InvalidQuery("At least one evaluation case is required.")

    if any(
        isinstance(n, bool)
        or not isinstance(n, int)
        or not 1 <= n <= MAX_TOP_K
        for n in (k, candidates)
    ):
        raise InvalidQuery(
            f"k and candidates must be between 1 and {MAX_TOP_K}."
        )

    if (
        not modes
        or any(mode not in MODES for mode in modes)
        or len(set(modes)) != len(modes)
    ):
        raise InvalidQuery("Evaluation modes must be valid and unique.")

    scores: dict[str, ModeScore] = {}

    for mode in modes:
        ranks: list[int | None] = []
        latencies: list[float] = []

        for case in cases:
            result = retriever.retrieve(
                workspace_id,
                case.question,
                mode=mode,
                top_k=k,
                candidates=candidates,
                index_config_id=index_config_id,
            )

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

            ranks.append(rank)
            latencies.append(result.stats.elapsed_ms)

        n = len(cases)

        scores[mode] = ModeScore(
            mode=mode,
            hit_at_1=sum(rank == 1 for rank in ranks) / n,
            hit_at_k=sum(rank is not None for rank in ranks) / n,
            mrr=sum(
                1 / rank
                for rank in ranks
                if rank is not None
            ) / n,
            ranks=ranks,
            mean_elapsed_ms=sum(latencies) / n,
        )

    return scores

def load_cases(path: str) -> list[EvalCase]:
    """Load JSON cases labelled by filename or document UUID."""
    with open(path, encoding="utf-8") as file:
        raw = json.load(file)

    if not isinstance(raw, list) or not raw:
        raise ValueError("Expected a non-empty list of evaluation cases.")

    cases: list[EvalCase] = []

    for i, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Case {i}: expected an object.")

        question = item.get("question")

        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Case {i}: question must be non-empty.")

        has_names = "relevant" in item
        has_ids = "relevant_document_ids" in item

        if has_names == has_ids:
            raise ValueError(
                f"Case {i}: provide exactly one relevance label type."
            )

        labels = item[
            "relevant" if has_names else "relevant_document_ids"
        ]

        if (
            not isinstance(labels, list)
            or not labels
            or any(
                not isinstance(value, str) or not value.strip()
                for value in labels
            )
        ):
            raise ValueError(
                f"Case {i}: relevance labels must be non-empty strings."
            )

        try:
            if has_names:
                case = EvalCase(
                    question.strip(),
                    relevant=frozenset(labels),
                )
            else:
                case = EvalCase(
                    question.strip(),
                    relevant_document_ids=frozenset(
                        UUID(value) for value in labels
                    ),
                )
        except ValueError as exc:
            raise ValueError(f"Case {i}: {exc}") from None

        cases.append(case)

    return cases
