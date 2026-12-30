"""Private HTTP transport. Only signed, bounded, verified query requests enter."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from fastapi import FastAPI, Request
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse, Response

from evalrag_ai.service.auth import InternalAuthError, verify_internal_token
from evalrag_ai.service.bridge import (
    Busy, Frame, QueryJob, QueryPool, RunFactory, StartFailure, StreamEnded,
)
from evalrag_ai.service.events import KEEP_ALIVE
from evalrag_ai.service.request import InvalidRequest, MAX_BODY_BYTES, parse_query


@dataclass(frozen=True, slots=True)
class HttpOptions:
    secret: bytes = field(repr=False)
    issuer: str = "assay-api"
    audience: str = "assay-ai"
    capacity: int = 4
    per_workspace: int = 2
    query_timeout: float = 60.0
    body_timeout: float = 10.0
    keepalive: float = 15.0
    write_timeout: float = 10.0
    shutdown_grace: float = 15.0

    def __post_init__(self):
        if (type(self.secret) is not bytes or len(self.secret) < 32 or not self.secret.strip()
                or not isinstance(self.issuer, str) or not self.issuer.strip()
                or not isinstance(self.audience, str) or not self.audience.strip()
                or not 0 < self.body_timeout <= 60
                or not 0 < self.keepalive <= 15
                or not 0 < self.write_timeout <= 60
                or not 0 <= self.shutdown_grace <= 60):
            raise ValueError("Invalid internal service configuration")


def problem(status: int, code: str, *, retry_after: bool = False) -> JSONResponse:
    return JSONResponse(
        {"type": f"urn:assay:problem:{code}", "status": status, "code": code},
        status_code=status, media_type="application/problem+json",
        headers={"Cache-Control": "no-store", **({"Retry-After": "1"} if retry_after else {})},
    )


class BodyTooLarge(Exception):
    pass


async def read_body(request: Request, timeout: float) -> bytes:
    lengths = request.headers.getlist("content-length")
    if lengths:
        length = lengths[0]
        if len(lengths) != 1 or not length.isascii() or not length.isdecimal() or len(length) > 10:
            raise InvalidRequest
        if int(length) > MAX_BODY_BYTES:
            raise BodyTooLarge

    buf = bytearray()
    async with asyncio.timeout(timeout):
        async for chunk in request.stream():
            if len(chunk) > MAX_BODY_BYTES - len(buf):
                raise BodyTooLarge
            buf.extend(chunk)

    if lengths and len(buf) != int(lengths[0]):
        raise InvalidRequest
    return bytes(buf)


def _transport_error(sequence: int, code: str) -> bytes:
    payload = json.dumps(
        {"code": code, "message": "The answer could not be completed."},
        separators=(",", ":"),
    )
    return f"id: {sequence}\nevent: error\ndata: {payload}\n\n".encode("utf-8")


class QueryResponse(Response):
    """Own the receive loop even on ASGI servers that do not detect idle disconnects.

    Admission happens before this object is returned. Every exit signals
    cancellation; only the worker releases the capacity slot.
    """

    def __init__(self, job: QueryJob, options: HttpOptions):
        super().__init__(media_type="text/event-stream")
        self.job = job
        self.options = options
        # Unknown response length; no compression/caching/proxy buffering.
        if "content-length" in self.headers:
            del self.headers["content-length"]
        self.headers["Cache-Control"] = "no-store, no-transform"
        self.headers["X-Accel-Buffering"] = "no"

    async def __call__(self, scope, receive, send):
        async def watch_disconnect():
            while True:
                if (await receive())["type"] == "http.disconnect":
                    return

        async def bounded_send(message):
            async with asyncio.timeout(self.options.write_timeout):
                await send(message)

        writer = asyncio.create_task(self._write(scope, receive, bounded_send))
        watcher = asyncio.create_task(watch_disconnect())
        try:
            done, _ = await asyncio.wait((writer, watcher), return_when=asyncio.FIRST_COMPLETED)
            if writer in done:
                await writer
            if watcher in done:
                await watcher
        except (OSError, TimeoutError):
            # A dead/stalled socket must not hold a model or DB slot forever.
            pass
        finally:
            self.job.cancel.set()
            for task in (writer, watcher):
                if not task.done():
                    task.cancel()
            await asyncio.gather(writer, watcher, return_exceptions=True)

    async def _write(self, scope, receive, send):
        job = self.job
        try:
            first = await job.next(max(0.0, job.deadline - time.monotonic()))
        except TimeoutError:
            job.cancel.set()
            await problem(504, "deadline_exceeded")(scope, receive, send)
            return
        except StreamEnded:
            if time.monotonic() >= job.deadline:
                await problem(504, "deadline_exceeded")(scope, receive, send)
            else:
                await problem(500, "internal_error")(scope, receive, send)
            return

        if isinstance(first, StartFailure):
            await problem(first.status, first.code)(scope, receive, send)
            return

        if time.monotonic() >= job.deadline:
            job.cancel.set()
            await problem(504, "deadline_exceeded")(scope, receive, send)
            return

        await send({"type": "http.response.start", "status": 200, "headers": self.raw_headers})
        count = 0
        frame = first
        while True:
            # Each dequeued Frame is one id-bearing SSE event. Comments have no id.
            if count > 0 and time.monotonic() >= job.deadline:
                job.cancel.set()
                await send({"type": "http.response.body",
                            "body": _transport_error(count + 1, "deadline_exceeded"), "more_body": False})
                return
            await send({"type": "http.response.body", "body": frame.body,
                        "more_body": not frame.terminal})
            count += 1
            if frame.terminal:
                return

            while True:
                left = job.deadline - time.monotonic()
                if left <= 0:
                    job.cancel.set()
                    await send({"type": "http.response.body",
                                "body": _transport_error(count + 1, "deadline_exceeded"), "more_body": False})
                    return
                try:
                    item = await job.next(min(self.options.keepalive, left))
                except TimeoutError:
                    if time.monotonic() < job.deadline:
                        await send({"type": "http.response.body", "body": KEEP_ALIVE, "more_body": True})
                    continue
                except StreamEnded:
                    code = "deadline_exceeded" if time.monotonic() >= job.deadline else "upstream_truncated"
                    await send({"type": "http.response.body",
                                "body": _transport_error(count + 1, code), "more_body": False})
                    return
                if not isinstance(item, Frame):
                    await send({"type": "http.response.body",
                                "body": _transport_error(count + 1, "internal_error"), "more_body": False})
                    return
                frame = item
                break


def build_app(options: HttpOptions, factory: RunFactory) -> FastAPI:
    pool = QueryPool(
        factory, capacity=options.capacity, per_workspace=options.per_workspace,
        timeout=options.query_timeout,
    )

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            await pool.shutdown(options.shutdown_grace)

    app = FastAPI(
        lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None,
        debug=False, redirect_slashes=False,
    )
    app.state.query_pool = pool

    @app.get("/healthz")
    async def health():
        return {"status": "ok"}

    @app.post("/internal/v1/query/stream")
    async def query_stream(request: Request):
        auth = request.headers.getlist("authorization")
        if len(auth) != 1 or len(auth[0]) > 4103:
            return problem(401, "unauthorized")
        scheme, _, token = auth[0].partition(" ")
        if scheme.lower() != "bearer" or not token:
            return problem(401, "unauthorized")
        content_types = request.headers.getlist("content-type")
        encodings = request.headers.getlist("content-encoding")
        if (len(content_types) != 1
                or content_types[0].split(";", 1)[0].strip().lower() != "application/json"
                or len(encodings) > 1
                or (encodings and encodings[0].lower() != "identity")):
            return problem(415, "unsupported_media_type")
        try:
            body = await read_body(request, options.body_timeout)
        except BodyTooLarge:
            return problem(413, "body_too_large")
        except (InvalidRequest, ClientDisconnect):
            return problem(400, "invalid_request")
        except TimeoutError:
            return problem(408, "request_timeout")

        try:
            claims = verify_internal_token(
                token, secret=options.secret, issuer=options.issuer,
                audience=options.audience, body=body,
            )
        except InternalAuthError:
            return problem(401, "unauthorized")

        if request.url.query:
            return problem(422, "invalid_request")

        try:
            query = parse_query(body)
        except InvalidRequest:
            return problem(422, "invalid_request")

        try:
            job = pool.start(claims, query)
        except Busy:
            return problem(429, "service_busy", retry_after=True)
        except Exception:
            return problem(503, "service_unavailable")
        return QueryResponse(job, options)

    return app
