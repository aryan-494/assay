import asyncio
import json
import time

import httpx
import pytest

from evalrag_ai.providers.gemini_chat import GeminiChat
from evalrag_ai.providers.llm import (
    LLMBadResponse,
    LLMConfigError,
    LLMDone,
    LLMRequest,
    LLMTimeout,
    LLMUnavailable,
)


KEY = "test-private-key"
REQUEST = LLMRequest("system rules", "private question")

GOOD = (
    b'data: {"candidates":[{"content":{"parts":'
    b'[{"text":"Answer [1]."}]},"finishReason":"STOP"}],'
    b'"usageMetadata":{"promptTokenCount":100,'
    b'"candidatesTokenCount":10}}\n\n'
)


def response(body=GOOD):
    return httpx.Response(
        200,
        content=body,
        headers={"content-type": "text/event-stream"},
    )


def make(handler, **kwargs):
    clients = []
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    def factory():
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        )

        clients.append(client)
        return client

    kwargs.setdefault("sleep", fake_sleep)
    kwargs.setdefault("rand", lambda: 1.0)

    chat = GeminiChat(
        KEY,
        "gemini-test-model",
        client_factory=factory,
        **kwargs,
    )

    return chat, clients, sleeps


def test_correct_request_and_response():
    captured = {}

    def handler(request):
        captured["request"] = request
        return response()

    chat, clients, _ = make(handler)

    assert list(chat.stream(REQUEST)) == [
        "Answer [1].",
        LLMDone(100, 10, "stop"),
    ]

    request = captured["request"]
    body = json.loads(request.content)

    assert request.method == "POST"
    assert request.headers["x-goog-api-key"] == KEY
    assert KEY not in str(request.url)
    assert request.url.params["alt"] == "sse"

    assert body["systemInstruction"]["parts"][0]["text"] == (
        REQUEST.system
    )

    assert body["contents"][0]["parts"][0]["text"] == (
        REQUEST.user
    )

    assert body["generationConfig"]["candidateCount"] == 1
    assert body["generationConfig"]["maxOutputTokens"] == 1024

    assert clients[0].is_closed


def test_transient_statuses_are_retried():
    statuses = iter([429, 503, 200])

    def handler(request):
        status = next(statuses)

        if status == 200:
            return response()

        return httpx.Response(status)

    chat, clients, sleeps = make(handler)

    assert list(chat.stream(REQUEST))[-1].finish_reason == "stop"
    assert sleeps == [0.5, 1.0]
    assert clients[0].is_closed


def test_retry_after_is_respected():
    statuses = iter([429, 200])

    def handler(request):
        if next(statuses) == 429:
            return httpx.Response(
                429,
                headers={"retry-after": "3"},
            )

        return response()

    chat, _, sleeps = make(handler)

    list(chat.stream(REQUEST))

    assert sleeps == [3.0]


def test_retry_after_cannot_exceed_remaining_deadline():
    chat, clients, sleeps = make(
        lambda request: httpx.Response(
            429,
            headers={"retry-after": "120"},
        ),
        total_timeout=1.0,
    )

    with pytest.raises(LLMTimeout):
        list(chat.stream(REQUEST))

    assert sleeps == []
    assert clients[0].is_closed


def test_retry_exhaustion_is_safe():
    calls = []

    def handler(request):
        calls.append(request)

        return httpx.Response(
            503,
            content=b"private provider response",
        )

    chat, clients, sleeps = make(handler, max_attempts=3)

    with pytest.raises(LLMUnavailable) as exc:
        list(chat.stream(REQUEST))

    assert len(calls) == 3
    assert len(sleeps) == 2
    assert "private provider response" not in str(exc.value)
    assert clients[0].is_closed


@pytest.mark.parametrize("status", [
    400, 401, 403, 404,
])
def test_configuration_errors_are_not_retried(status):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(status)

    chat, _, sleeps = make(handler)

    with pytest.raises(LLMConfigError):
        list(chat.stream(REQUEST))

    assert len(calls) == 1
    assert sleeps == []


def test_redirects_are_not_followed():
    calls = []

    def handler(request):
        calls.append(request)

        return httpx.Response(
            302,
            headers={"location": "https://example.com/"},
        )

    chat, _, _ = make(handler)

    with pytest.raises(LLMBadResponse):
        list(chat.stream(REQUEST))

    assert len(calls) == 1


def test_connection_failure_retries_without_leaking_details():
    calls = []

    def handler(request):
        calls.append(request)

        raise httpx.ConnectError(
            "private connection details",
            request=request,
        )

    chat, _, sleeps = make(handler, max_attempts=2)

    with pytest.raises(LLMUnavailable) as exc:
        list(chat.stream(REQUEST))

    assert len(calls) == 2
    assert sleeps == [0.5]
    assert "private connection details" not in str(exc.value)


def test_wrong_response_type_is_rejected():
    chat, _, sleeps = make(
        lambda request: httpx.Response(
            200,
            json={"unexpected": True},
        )
    )

    with pytest.raises(LLMBadResponse, match="SSE"):
        list(chat.stream(REQUEST))

    assert sleeps == []


def test_incomplete_accepted_response_is_not_retried():
    calls = []

    def handler(request):
        calls.append(request)

        return response(
            b'data: {"candidates":[{"content":{"parts":'
            b'[{"text":"partial answer"}]}}]}\n\n'
        )

    chat, clients, sleeps = make(handler)

    with pytest.raises(LLMBadResponse, match="terminal"):
        list(chat.stream(REQUEST))

    assert len(calls) == 1
    assert sleeps == []
    assert clients[0].is_closed


def test_midstream_disconnect_is_not_retried():
    calls = []

    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield (
                b'data: {"candidates":[{"content":{"parts":'
                b'[{"text":"partial"}]}}]}\n\n'
            )

            raise httpx.ReadError("private failure")

    def handler(request):
        calls.append(request)

        return httpx.Response(
            200,
            stream=BrokenStream(),
            headers={"content-type": "text/event-stream"},
        )

    chat, clients, sleeps = make(handler)

    stream = chat.stream(REQUEST)

    assert next(stream) == "partial"

    with pytest.raises(LLMUnavailable) as exc:
        next(stream)

    assert "private failure" not in str(exc.value)
    assert len(calls) == 1
    assert sleeps == []
    assert clients[0].is_closed


def test_closing_iterator_releases_response_and_client():
    closed = []

    class TrackingStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield GOOD

        async def aclose(self):
            closed.append(True)

    chat, clients, _ = make(
        lambda request: httpx.Response(
            200,
            stream=TrackingStream(),
            headers={"content-type": "text/event-stream"},
        )
    )

    stream = chat.stream(REQUEST)

    assert next(stream) == "Answer [1]."

    stream.close()

    assert closed
    assert clients[0].is_closed


def test_total_deadline_cancels_stalled_connection():
    async def handler(request):
        await asyncio.sleep(10)
        return response()

    chat, clients, _ = make(
        handler,
        total_timeout=0.05,
    )

    started = time.monotonic()

    with pytest.raises(LLMTimeout):
        list(chat.stream(REQUEST))

    assert time.monotonic() - started < 2
    assert clients[0].is_closed


def test_total_deadline_cancels_stalled_response_body():
    class SlowStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.sleep(10)
            yield GOOD

    chat, clients, _ = make(
        lambda request: httpx.Response(
            200,
            stream=SlowStream(),
            headers={"content-type": "text/event-stream"},
        ),
        total_timeout=0.05,
    )

    started = time.monotonic()

    with pytest.raises(LLMTimeout):
        list(chat.stream(REQUEST))

    assert time.monotonic() - started < 2
    assert clients[0].is_closed


def test_expired_request_never_opens_client():
    chat, clients, _ = make(
        lambda request: response()
    )

    request = LLMRequest(
        "rules",
        "question",
        deadline=time.monotonic() - 1,
    )

    with pytest.raises(LLMTimeout):
        list(chat.stream(request))

    assert clients == []


@pytest.mark.parametrize("model", [
    "", "a b", "../model", "model/other", "model?x=1",
])
def test_bad_model_names_rejected(model):
    with pytest.raises(LLMConfigError):
        GeminiChat(KEY, model)


@pytest.mark.parametrize("options", [
    {"max_attempts": 0},
    {"max_attempts": True},
    {"read_timeout": 0},
    {"connect_timeout": float("inf")},
    {"total_timeout": -1},
    {"base_delay": 10, "max_delay": 1},
])
def test_invalid_transport_configuration(options):
    with pytest.raises(LLMConfigError):
        GeminiChat(KEY, "gemini-test", **options)


def test_missing_api_key():
    with pytest.raises(LLMConfigError):
        GeminiChat("", "gemini-test")
