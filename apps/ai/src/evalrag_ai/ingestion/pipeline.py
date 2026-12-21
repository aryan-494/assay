"""Pure processing: bytes -> normalized text -> chunks with offsets and page ranges. No database, no network."""
from __future__ import annotations

import hashlib
from bisect import bisect_right
from dataclasses import dataclass

from evalrag_ai.ingestion.chunkers import chunk_text
from evalrag_ai.ingestion.errors import RecipeError
from evalrag_ai.ingestion.parsers import PageSpan, ParsedDocument, ParseLimits, parse_document

PARSE_VERSION = "1"  # bump when parsing or normalization output changes; stored on documents.parse_version


@dataclass(frozen=True, slots=True)
class Chunk:
    ordinal: int
    start: int
    end: int
    text: str
    sha256: bytes
    token_count: int
    page_start: int | None
    page_end: int | None


@dataclass(frozen=True, slots=True)
class Processed:
    parsed: ParsedDocument
    chunks: list[Chunk]


def estimate_tokens(text: str) -> int:
    """Rough estimate (about 4 characters per token). Real usage accounting comes from provider responses later."""
    return max(1, (len(text) + 3) // 4)


def _page_of(pos: int, pages: tuple[PageSpan, ...], ends: list[int]) -> int | None:
    if not pages:
        return None
    idx = min(bisect_right(ends, pos), len(pages) - 1)  # first page whose end is beyond pos
    return pages[idx].page


def process_document(
    data: bytes, mime_type: str, *, chunk_strategy: str, chunk_size: int, chunk_overlap: int, limits: ParseLimits | None = None
) -> Processed:
    if chunk_strategy != "recursive":
        raise RecipeError(f"Chunk strategy {chunk_strategy!r} is not implemented by this worker (only 'recursive').")
    parsed = parse_document(data, mime_type, limits)
    ends = [p.end for p in parsed.pages]
    chunks = [
        Chunk(
            ordinal=c.ordinal,
            start=c.start,
            end=c.end,
            text=c.text,
            sha256=hashlib.sha256(c.text.encode("utf-8")).digest(),
            token_count=estimate_tokens(c.text),
            page_start=_page_of(c.start, parsed.pages, ends),
            page_end=_page_of(c.end - 1, parsed.pages, ends),
        )
        for c in chunk_text(parsed.text, chunk_size, chunk_overlap)
    ]
    return Processed(parsed=parsed, chunks=chunks)
