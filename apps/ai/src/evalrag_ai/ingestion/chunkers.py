"""Recursive character chunker that returns exact offsets into the source text.

Guarantees (tested, including with random text):
  1. chunk.text == source[chunk.start:chunk.end] for every chunk
  2. every non-whitespace character of the source is inside at least one chunk (nothing is lost)
  3. chunk length <= chunk_size; consecutive chunks overlap by <= chunk_overlap characters
  4. starts and ends strictly increase, so no chunk is wholly contained in another
Chunks are trimmed of leading/trailing whitespace (offsets are adjusted, so (1) still holds).
Sizes and offsets count Unicode code points (Python str indices), not UTF-16 units or bytes.
"""
from __future__ import annotations

from dataclasses import dataclass

SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ")


@dataclass(frozen=True, slots=True)
class TextChunk:
    ordinal: int
    start: int
    end: int
    text: str


def _split_pieces(text: str, lo: int, hi: int, size: int, seps: tuple[str, ...]) -> list[tuple[int, int]]:
    """Contiguous (start, end) pieces covering text[lo:hi], each <= size. The separator stays on the left piece."""
    if hi - lo <= size:
        return [(lo, hi)]
    for i, sep in enumerate(seps):
        pieces: list[tuple[int, int]] = []
        cursor = lo
        while True:
            pos = text.find(sep, cursor, hi)
            if pos == -1:
                break
            end = pos + len(sep)
            if end >= hi:
                break
            pieces.append((cursor, end))
            cursor = end
        if not pieces:
            continue
        pieces.append((cursor, hi))
        out: list[tuple[int, int]] = []
        for a, b in pieces:
            out.extend([(a, b)] if b - a <= size else _split_pieces(text, a, b, size, seps[i + 1 :]))
        return out
    return [(s, min(s + size, hi)) for s in range(lo, hi, size)]  # no separator at all: hard split


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[TextChunk]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= overlap < chunk_size")
    if not text:
        return []

    pieces = _split_pieces(text, 0, len(text), chunk_size, SEPARATORS)
    n = len(pieces)
    spans: list[tuple[int, int]] = []
    i = 0
    while i < n:
        start = pieces[i][0]
        j = i
        while j + 1 < n and pieces[j + 1][1] - start <= chunk_size:
            j += 1
        end = pieces[j][1]
        spans.append((start, end))
        if j + 1 >= n:
            break
        # Next chunk starts at the earliest piece that (a) keeps the overlap <= chunk_overlap and
        # (b) still leaves room to include piece j+1, so every chunk reaches past the previous one.
        k = j + 1
        while k - 1 > i and end - pieces[k - 1][0] <= chunk_overlap and pieces[j + 1][1] - pieces[k - 1][0] <= chunk_size:
            k -= 1
        i = k

    chunks: list[TextChunk] = []
    for start, end in spans:
        piece = text[start:end]
        lead = len(piece) - len(piece.lstrip())
        trimmed = piece.strip()
        if not trimmed:
            continue
        s = start + lead
        e = s + len(trimmed)
        # Trimming can leave a chunk that only differed from its neighbour by whitespace: drop containment.
        while chunks and chunks[-1].start >= s and chunks[-1].end <= e:
            chunks.pop()
        if chunks and e <= chunks[-1].end:
            continue
        chunks.append(TextChunk(ordinal=len(chunks), start=s, end=e, text=trimmed))
    return chunks
