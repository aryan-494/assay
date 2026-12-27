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
