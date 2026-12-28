"""Typed retrieval evidence and citation contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol
from uuid import UUID


@dataclass(frozen=True, slots=True)
class ContextChunk:
    """Original retrieval result, before prompt truncation."""

    chunk_id: UUID
    document_id: UUID
    filename: str = field(repr=False)
    ordinal: int
    content: str = field(repr=False)
    page_start: int | None
    page_end: int | None
    char_start: int
    char_end: int
    score: float
    retrieval_rank: int

    original_rank: int | None = None
    rerank_score: float | None = None


@dataclass(frozen=True, slots=True)
class PromptPassage:
    """Exact evidence presented to the model."""

    ordinal: int
    chunk: ContextChunk
    text: str = field(repr=False)
    truncated: bool = False


@dataclass(frozen=True, slots=True)
class BuiltContext:
    message: str = field(repr=False)
    passages: tuple[PromptPassage, ...]
    context_chars: int


@dataclass(frozen=True, slots=True)
class Citation:
    ordinal: int
    chunk_id: UUID
    document_id: UUID
    filename: str
    page_start: int | None
    page_end: int | None

    # These offsets identify the original source chunk.
    char_start: int
    char_end: int

    snippet: str
    score: float
    rerank_score: float | None = None


class ContextRetriever(Protocol):
    def retrieve(
        self,
        workspace_id: UUID,
        question: str,
        *,
        top_k: int,
        index_config_id: UUID,
    ) -> list[ContextChunk]:
        ...


@dataclass(frozen=True, slots=True)
class AnswerStats:
    retrieved: int = 0
    context_chunks: int = 0
    context_chars: int = 0
    truncated_passages: int = 0

    retrieval_ms: float = 0.0
    evidence_ms: float = 0.0
    generation_ms: float = 0.0
    first_token_ms: float | None = None
    total_ms: float = 0.0

    input_tokens: int | None = None
    output_tokens: int | None = None

    provider: str | None = None
    model: str | None = None
    prompt_version: str = "v1"

    generation_attempted: bool = False
    run_recorded: bool = False


@dataclass(frozen=True, slots=True)
class AgentStats:
    """Counters for the agentic flow. Never contains text."""

    retrieval_rounds: int = 0
    unique_queries: int = 0
    graded: int = 0
    relevant: int = 0
    logical_calls: int = 0
    repair_calls: int = 0
    generations: int = 0
    verifications: int = 0
    regenerations: int = 0


@dataclass(frozen=True, slots=True)
class AnswerResult:
    run_id: UUID
    answer: str
    citations: tuple[Citation, ...]
    refused: bool
    refusal_reason: str | None
    truncated: bool
    invalid_markers: tuple[int, ...]
    malformed_markers: int
    stats: AnswerStats

    # Set only by the agentic flow.
    route: str | None = None
    agent: AgentStats | None = None

    # Set only when verification is enabled. True: every checked claim
    # passed; False: rejected as unsupported; None: not verified.
    grounded: bool | None = None
    regenerations: int = 0


@dataclass(frozen=True, slots=True)
class AnswerEvent:
    kind: str
    run_id: UUID

    node: str | None = None
    status: str | None = None

    text: str | None = None
    provisional: bool = False

    result: AnswerResult | None = None

    code: str | None = None
    message: str | None = None

    elapsed_ms: float | None = None

    # Safe, text-free metadata for step events (counts and labels).
    data: dict | None = None
