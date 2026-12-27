"""Incremental, resource-bounded Server-Sent Events decoder."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator

from evalrag_ai.providers.llm import (
    LLMBadResponse,
    LLMTimeout,
)


MAX_SSE_EVENT_BYTES = 512 * 1024
MAX_SSE_STREAM_BYTES = 16 * 1024 * 1024


def _positive_integer(value: object) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value > 0
    )


def iter_sse_data(
    chunks: Iterable[bytes],
    *,
    max_event_bytes: int = MAX_SSE_EVENT_BYTES,
    max_stream_bytes: int = MAX_SSE_STREAM_BYTES,
    deadline: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> Iterator[str]:
    """Yield complete SSE data events.

    Supports LF, CRLF, CR, multiline data and split UTF-8 sequences.
    An unterminated data event is rejected instead of accepted.
    """

    if not _positive_integer(max_event_bytes):
        raise ValueError("Invalid SSE event limit.")

    if not _positive_integer(max_stream_bytes):
        raise ValueError("Invalid SSE stream limit.")

    def check_deadline() -> None:
        if deadline is not None and clock() >= deadline:
            raise LLMTimeout("The request deadline passed.")

    line = bytearray()
    data_lines: list[str] = []

    event_size = 0
    total_size = 0

    first_line = True
    previous_cr = False

    check_deadline()

    for chunk in chunks:
        check_deadline()

        if not isinstance(chunk, bytes):
            raise LLMBadResponse(
                "Invalid language model stream data."
            )

        total_size += len(chunk)

        if total_size > max_stream_bytes:
            raise LLMBadResponse(
                "The language model stream exceeded its size limit."
            )

        for byte in chunk:
            # A CR already terminated the line. Ignore its paired LF.
            if previous_cr:
                previous_cr = False

                if byte == 10:
                    continue

            event_size += 1

            if event_size > max_event_bytes:
                raise LLMBadResponse(
                    "A language model event exceeded its size limit."
                )

            if byte not in (10, 13):
                line.append(byte)
                continue

            previous_cr = byte == 13

            raw = bytes(line)
            line.clear()

            if first_line:
                first_line = False

                if raw.startswith(b"\xef\xbb\xbf"):
                    raw = raw[3:]

            try:
                decoded = raw.decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                raise LLMBadResponse(
                    "The language model stream contained invalid UTF-8."
                ) from None

            # A blank line terminates an SSE event.
            if not decoded:
                event_size = 0

                if data_lines:
                    payload = "\n".join(data_lines)
                    data_lines.clear()

                    check_deadline()
                    yield payload

                continue

            # SSE comments are often used as keepalive messages.
            if decoded.startswith(":"):
                continue

            name, _, value = decoded.partition(":")

            if value.startswith(" "):
                value = value[1:]

            if name == "data":
                data_lines.append(value)

            # Other SSE fields are not needed by the Gemini client.

    check_deadline()

    if line or data_lines:
        raise LLMBadResponse(
            "The language model stream ended with an incomplete event."
        )
