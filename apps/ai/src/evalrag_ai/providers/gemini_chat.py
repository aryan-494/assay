"""Gemini streaming REST adapter with bounded retries and deadlines."""

from __future__ import annotations

import asyncio
import logging
import math
import random
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from email.utils import parsedate_to_datetime
from urllib.parse import quote

import httpx

from evalrag_ai.providers.gemini_events import parse_gemini_events
from evalrag_ai.providers.llm import (
    LLMBadResponse,
    LLMConfigError,
    LLMDone,
    LLMError,
    LLMRequest,
    LLMTimeout,
    LLMUnavailable,
)
from evalrag_ai.providers.sse import iter_sse_data


log = logging.getLogger(__name__)

_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def _number(value, lower, upper):
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and lower <= value <= upper
        and math.isfinite(value)
    )


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None

    try:
        seconds = float(value)

        if math.isfinite(seconds) and seconds >= 0:
            return seconds

        return None
    except (ValueError, OverflowError):
        pass

    try:
        date = parsedate_to_datetime(value)

        if date.tzinfo is None:
            return None

        return max(0.0, date.timestamp() - time.time())
    except (ValueError, TypeError, OverflowError, OSError):
        return None


class GeminiChat:
    provider = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        client_factory: Callable[[], httpx.AsyncClient] | None = None,
        max_attempts: int = 3,
        base_delay: float = 0.5,
        max_delay: float = 8.0,
        connect_timeout: float = 10.0,
        read_timeout: float = 30.0,
        total_timeout: float = 60.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rand: Callable[[], float] = random.random,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if (
            not isinstance(api_key, str)
            or not api_key
            or any(not 33 <= ord(c) <= 126 for c in api_key)
        ):
            raise LLMConfigError(
                "Invalid Gemini API key."
            )

        if (
            not isinstance(model, str)
            or not _MODEL_NAME.fullmatch(model)
        ):
            raise LLMConfigError(
                "Invalid Gemini model name."
            )

        if (
            isinstance(max_attempts, bool)
            or not isinstance(max_attempts, int)
            or not 1 <= max_attempts <= 6
        ):
            raise LLMConfigError(
                "Invalid Gemini retry limit."
            )

        if (
            not _number(base_delay, 0, 60)
            or not _number(max_delay, 0, 300)
            or base_delay > max_delay
        ):
            raise LLMConfigError(
                "Invalid retry backoff configuration."
            )

        for timeout in (
            connect_timeout,
            read_timeout,
            total_timeout,
        ):
            if not _number(timeout, 0.001, 600):
                raise LLMConfigError(
                    "Invalid Gemini timeout configuration."
                )

        self.model = model
        self._key = api_key

        self._client_factory = client_factory or (
            lambda: httpx.AsyncClient(
                follow_redirects=False,
                trust_env=False,
            )
        )

        self._attempts = max_attempts
        self._base_delay = base_delay
        self._max_delay = max_delay

        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self._total_timeout = total_timeout

        self._sleep = sleep
        self._rand = rand
        self._clock = clock

    def _remaining(self, deadline: float) -> float:
        remaining = deadline - self._clock()

        if remaining <= 0:
            raise LLMTimeout("The request deadline passed.")

        return remaining

    def _timeout(self, deadline: float) -> httpx.Timeout:
        remaining = self._remaining(deadline)

        return httpx.Timeout(
            min(self._read_timeout, remaining),
            connect=min(self._connect_timeout, remaining),
        )

    async def _backoff(
        self,
        attempt: int,
        retry_after: float | None,
        deadline: float,
    ) -> None:
        wait = self._rand() * min(
            self._max_delay,
            self._base_delay * 2**attempt,
        )

        if retry_after is not None:
            # Do not retry sooner than the provider requested.
            wait = max(wait, retry_after)

        if wait >= self._remaining(deadline):
            raise LLMTimeout(
                "The deadline would pass before the next retry."
            )

        await self._sleep(wait)

    async def _http_bytes(
        self,
        request: LLMRequest,
        deadline: float,
    ) -> AsyncIterator[bytes]:
        url = (
            f"{_BASE_URL}/models/"
            f"{quote(self.model, safe='')}"
            ":streamGenerateContent?alt=sse"
        )

        headers = {
            "x-goog-api-key": self._key,
            "content-type": "application/json",
            "accept": "text/event-stream",
            "accept-encoding": "identity",
        }

        body = {
            "systemInstruction": {
                "parts": [{"text": request.system}],
            },
            "contents": [{
                "role": "user",
                "parts": [{"text": request.user}],
            }],
            "generationConfig": {
                "candidateCount": 1,
                "temperature": request.temperature,
                "maxOutputTokens": request.max_output_tokens,
            },
        }

        if request.response_format == "json":
            body["generationConfig"]["responseMimeType"] = (
                "application/json"
            )

        async with self._client_factory() as client:
            last: LLMError = LLMUnavailable(
                "The language model service is unavailable."
            )

            for attempt in range(self._attempts):
                self._remaining(deadline)

                accepted = False
                retry_after = None

                try:
                    async with client.stream(
                        "POST",
                        url,
                        headers=headers,
                        json=body,
                        timeout=self._timeout(deadline),
                        follow_redirects=False,
                    ) as response:
                        status = response.status_code

                        if status == 200:
                            # Never replay an accepted response stream.
                            accepted = True

                            content_type = (
                                response.headers
                                .get("content-type", "")
                                .split(";", 1)[0]
                                .strip()
                                .lower()
                            )

                            if content_type != "text/event-stream":
                                raise LLMBadResponse(
                                    "Expected an SSE model response."
                                )

                            encoding = response.headers.get(
                                "content-encoding", "identity"
                            ).lower()

                            if encoding != "identity":
                                raise LLMBadResponse(
                                    "Unexpected model stream encoding."
                                )

                            async for chunk in response.aiter_bytes():
                                self._remaining(deadline)
                                yield chunk

                            return

                        if status in (401, 403):
                            raise LLMConfigError(
                                "Gemini rejected the credentials."
                            )

                        if status in (400, 404):
                            raise LLMConfigError(
                                "Gemini rejected the request or model."
                            )

                        if status != 429 and not 500 <= status <= 599:
                            raise LLMBadResponse(
                                f"Unexpected Gemini HTTP status {status}."
                            )

                        retry_after = _retry_after(
                            response.headers.get("retry-after")
                        )

                        # Do not read or expose error response bodies.
                        last = LLMUnavailable(
                            f"Gemini is busy or unavailable (HTTP {status})."
                        )

                except httpx.TimeoutException:
                    last = LLMTimeout(
                        "The Gemini request timed out."
                    )

                    if accepted:
                        raise last from None

                except httpx.HTTPError:
                    last = LLMUnavailable(
                        "The Gemini connection failed."
                    )

                    if accepted:
                        raise last from None

                if attempt + 1 < self._attempts:
                    await self._backoff(
                        attempt,
                        retry_after,
                        deadline,
                    )

            raise last

    async def _next_chunk(self, source, deadline):
        # Unlike an HTTP read timeout, this covers the whole await,
        # including connection setup, retries and individual reads.
        async with asyncio.timeout(self._remaining(deadline)):
            return await anext(source)

    async def _close_source(self, source) -> None:
        try:
            async with asyncio.timeout(5.0):
                await source.aclose()
        except Exception:
            log.warning("Could not completely close the Gemini stream.")

    def stream(
        self,
        request: LLMRequest,
    ) -> Iterator[str | LLMDone]:
        if not isinstance(request, LLMRequest):
            raise LLMConfigError(
                "Expected a validated language model request."
            )

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise LLMConfigError(
                "Use the synchronous Gemini adapter outside an "
                "active asyncio event loop."
            )

        deadline = self._clock() + self._total_timeout

        if request.deadline is not None:
            deadline = min(deadline, request.deadline)

        self._remaining(deadline)

        with asyncio.Runner() as runner:
            source = self._http_bytes(request, deadline)

            def chunks():
                while True:
                    try:
                        yield runner.run(
                            self._next_chunk(source, deadline)
                        )
                    except StopAsyncIteration:
                        return
                    except TimeoutError:
                        raise LLMTimeout(
                            "The Gemini request deadline passed."
                        ) from None

            try:
                events = iter_sse_data(
                    chunks(),
                    deadline=deadline,
                    clock=self._clock,
                )

                yield from parse_gemini_events(events)

            except LLMError:
                raise

            except Exception:
                raise LLMUnavailable(
                    "The Gemini request could not be completed."
                ) from None

            finally:
                runner.run(self._close_source(source))
