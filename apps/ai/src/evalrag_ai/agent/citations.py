"""Bounded streaming citation validation and exact-evidence citations."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence

from evalrag_ai.agent.limits import MAX_GENERATION_TOP_K
from evalrag_ai.agent.prompts import SENTINEL
from evalrag_ai.agent.types import Citation, PromptPassage
from evalrag_ai.providers.llm import LLMBadResponse


MAX_MARKER_CHARS = 128
MAX_GENERATED_CHARS = 100_000
SNIPPET_CHARS = 240

_GROUP = re.compile(
    r"\s*[0-9]{1,9}(?:\s*[,;]\s*[0-9]{1,9})*\s*"
)

_NUMBER = re.compile(r"[0-9]+")

_UNSAFE = re.compile(
    r"[\x00-\x08\x0b-\x1f\x7f-\x9f"
    r"\u202a-\u202e\u2066-\u2069\ud800-\udfff]"
)


def _empty_marker_prefix(body: str) -> bool:
    return all(
        char.isspace() or unicodedata.category(char) == "Cf"
        for char in body
    )


def _numeric_like(body: str) -> bool:
    for char in body:
        if char.isspace() or unicodedata.category(char) == "Cf":
            continue

        return char.isdigit() or char in "+-–−"

    return False


class StreamingCitationFilter:
    """Stateful parser whose output is independent of token boundaries."""

    def __init__(self, n_passages: int) -> None:
        if (
            isinstance(n_passages, bool)
            or not isinstance(n_passages, int)
            or not 0 <= n_passages <= MAX_GENERATION_TOP_K
        ):
            raise ValueError("Invalid citation passage count.")

        self._n = n_passages

        self._cited: set[int] = set()
        self._invalid: set[int] = set()
        self.malformed_markers = 0

        self._parts: list[str] = []
        self._prefix = ""
        self._checking_prefix = True

        self._bracket: str | None = None
        self._discard = False
        self._finished = False
        self._received_chars = 0

        self.is_sentinel = False

    @property
    def cited(self) -> frozenset[int]:
        return frozenset(self._cited)

    @property
    def invalid(self) -> frozenset[int]:
        return frozenset(self._invalid)

    @property
    def text(self) -> str:
        return "".join(self._parts)

    def _normalize_marker(self, body: str) -> str:
        if not _numeric_like(body):
            return "[" + body + "]"

        if not _GROUP.fullmatch(body):
            self.malformed_markers += 1
            return ""

        numbers = list(dict.fromkeys(
            int(value)
            for value in _NUMBER.findall(body)
        ))

        good = []

        for number in numbers:
            if 1 <= number <= self._n:
                self._cited.add(number)
                good.append(number)
            else:
                self._invalid.add(number)

        return "".join(f"[{number}]" for number in good)

    def _flush_incomplete(self, out: list[str], *, nested=False) -> None:
        if self._bracket is None:
            return

        body = self._bracket[1:]

        if _numeric_like(body) or (
            nested and _empty_marker_prefix(body)
        ):
            self.malformed_markers += 1
        else:
            out.append(self._bracket)

        self._bracket = None

    def _consume(self, char: str, out: list[str]) -> None:
        if self._discard:
            if char == "]":
                self._discard = False

            elif char == "[":
                self._discard = False
                self._bracket = "["

            return

        if self._bracket is None:
            if char == "[":
                self._bracket = "["
            else:
                out.append(char)

            return

        if char == "[":
            self._flush_incomplete(out, nested=True)
            self._bracket = "["
            return

        if char == "]":
            out.append(
                self._normalize_marker(self._bracket[1:])
            )

            self._bracket = None
            return

        self._bracket += char

        if len(self._bracket) > MAX_MARKER_CHARS:
            body = self._bracket[1:]

            if _numeric_like(body) or _empty_marker_prefix(body):
                self.malformed_markers += 1
                self._discard = True

            else:
                out.append(self._bracket)

            self._bracket = None

    def _start(self, char: str, out: list[str]) -> None:
        # Normalize leading whitespace without buffering arbitrarily.
        if not self._prefix and char.isspace():
            return

        self._prefix += char

        if SENTINEL.startswith(self._prefix):
            return

        if (
            self._prefix.startswith(SENTINEL)
            and len(self._prefix) == len(SENTINEL) + 1
            and not (char.isalnum() or char == "_")
        ):
            self.is_sentinel = True
            self._checking_prefix = False
            self._prefix = ""
            return

        # Not a refusal sentinel. Process the buffered prefix normally.
        self._checking_prefix = False

        for item in self._prefix:
            self._consume(item, out)

        self._prefix = ""

    def _emit(self, out: list[str]) -> str:
        text = "".join(out)

        if text:
            self._parts.append(text)

        return text

    def feed(self, chunk: str) -> str:
        if self._finished:
            raise LLMBadResponse(
                "Received text after finalization."
            )

        if not isinstance(chunk, str):
            raise LLMBadResponse(
                "Invalid language model text."
            )

        self._received_chars += len(chunk)

        if self._received_chars > MAX_GENERATED_CHARS:
            raise LLMBadResponse(
                "The generated answer exceeded its size limit."
            )

        out: list[str] = []

        for char in _UNSAFE.sub("", chunk):
            if self.is_sentinel:
                continue

            if self._checking_prefix:
                self._start(char, out)
            else:
                self._consume(char, out)

        return self._emit(out)

    def finish(self) -> str:
        if self._finished:
            return ""

        self._finished = True
        out: list[str] = []

        if self._checking_prefix:
            if self._prefix == SENTINEL:
                self.is_sentinel = True

            elif self._prefix:
                for char in self._prefix:
                    self._consume(char, out)

        self._prefix = ""

        if not self.is_sentinel:
            self._flush_incomplete(out)

        return self._emit(out)


def validate_markers(
    text: str,
    n_passages: int,
) -> tuple[str, list[int], list[int]]:
    parser = StreamingCitationFilter(n_passages)

    parser.feed(text)
    parser.finish()

    return (
        parser.text,
        sorted(parser.cited),
        sorted(parser.invalid),
    )


def build_citations(
    passages: Sequence[PromptPassage],
    cited: Iterable[int],
) -> list[Citation]:
    numbers = list(cited)

    for number in numbers:
        if (
            isinstance(number, bool)
            or not isinstance(number, int)
            or not 1 <= number <= len(passages)
        ):
            raise LLMBadResponse(
                "Citation does not map to supplied evidence."
            )

    for expected, passage in enumerate(passages, 1):
        if passage.ordinal != expected:
            raise LLMBadResponse(
                "Invalid supplied passage ordering."
            )

    citations = []

    for number in sorted(set(numbers)):
        passage = passages[number - 1]
        chunk = passage.chunk

        citations.append(Citation(
            ordinal=number,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            filename=chunk.filename,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            snippet=" ".join(passage.text.split())[:SNIPPET_CHARS],
            score=chunk.score,
            rerank_score=chunk.rerank_score,
        ))

    return citations
