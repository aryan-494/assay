"""Exercise the optional HTTP service without a DB or model credentials."""

import asyncio
import hashlib
import json
import socket
import threading
import time
import unittest
from contextlib import contextmanager
from types import SimpleNamespace as NS
from uuid import uuid4

import httpx
import jwt
import uvicorn

from evalrag_ai.core.config import SettingsError
from evalrag_ai.service.config import ServiceSettings
from evalrag_ai.service.bridge import PreparedRun, StartFailure
from evalrag_ai.service.http import HttpOptions, build_app
from evalrag_ai.service.request import MAX_BODY_BYTES

SECRET = b"service-contract-test-secret-000000000"
WS, USER, RECIPE = uuid4(), uuid4(), uuid4()
PATH = "/internal/v1/query/stream"


def body(**extra):
    return json.dumps({
        "question": "Refund policy?", "conversation": [],
        "index_config_id": str(RECIPE), "pipeline_config": {"top_k": 3},
        **extra,
    }).encode()


def signed(raw, *, workspace=WS, rid=None, **extra):
    now = int(time.time())
    return jwt.encode({
        "iss": "assay-api", "aud": "assay-ai", "iat": now, "exp": now + 60,
        "wid": str(workspace), "uid": str(USER), "rid": str(rid or uuid4()),
        "bh": hashlib.sha256(raw).hexdigest(), **extra,
    }, SECRET, algorithm="HS256", headers={"typ": "JWT"})


def headers(raw, **extra):
    return {"Authorization": "Bearer " + signed(raw, **extra),
            "Content-Type": "application/json"}


def events(rid, *, fail=False, token=False):
    yield NS(kind="step", run_id=rid, node="classify", status="start")
    if token:
        yield NS(kind="token", run_id=rid, text="DO NOT LEAK")
    if fail:
        yield NS(kind="error", run_id=rid, code="llm_timeout", message="private info")
        return
    yield NS(kind="step", run_id=rid, node="classify", status="end", elapsed_ms=1)
    yield NS(kind="step", run_id=rid, node="finalize", status="start")
    yield NS(kind="step", run_id=rid, node="finalize", status="end", elapsed_ms=2)
    yield NS(kind="final", run_id=rid, result=NS(
        run_id=rid, stats=NS(run_recorded=True, total_ms=2), refused=False,
        truncated=False, grounded=True, route="in_scope", regenerations=0,
        answer="Within 30 days [1].", citations=(NS(
            ordinal=1, chunk_id=uuid4(), document_id=uuid4(),
            filename="refunds.txt", page_start=None, page_end=None,
            snippet="Within 30 days.", score=1.0,
        ),), refusal_reason=None, invalid_markers=(), malformed_markers=0,
    ))


def frames(raw):
    out = []
    for record in raw.decode().strip().split("\n\n"):
        if record.startswith(":"):
            continue
        lines = record.split("\n")
        out.append((int(lines[0][4:]), lines[1][7:], json.loads(lines[2][6:])))
    return out


def options(**kw):
    return HttpOptions(SECRET, **({"query_timeout": 2.0, "keepalive": 0.03} | kw))


class HttpTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.closed = 0

        @contextmanager
        def factory(claims, query, cancel, deadline):
            self.calls.append((claims, query))
            rid = uuid4()
            try:
                yield PreparedRun(rid, events(rid))
            finally:
                self.closed += 1

        self.app = build_app(options(), factory)

    async def request(self, raw, hdr=None, app=None):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app or self.app),
            base_url="http://service",
        ) as c:
            return await c.post(PATH, content=raw, headers=hdr if hdr is not None else headers(raw))

    async def test_success_and_header_contract(self):
        response = await self.request(body())
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        self.assertEqual(response.headers["x-accel-buffering"], "no")
        self.assertNotIn("content-length", response.headers)
        data = frames(response.content)
        self.assertEqual([f[0] for f in data], list(range(1, len(data) + 1)))
        self.assertEqual(data[0][1], "run.started")
        self.assertEqual(data[-1][1], "final")
        self.assertEqual(data[0][2]["runId"], data[-1][2]["runId"])
        self.assertTrue(data[-1][2]["grounded"])
        claims, query = self.calls[0]
        self.assertEqual((claims.workspace_id, claims.user_id), (WS, USER))
        self.assertEqual((query.index_config_id, query.top_k), (RECIPE, 3))
        self.assertEqual(self.closed, 1)
        self.assertEqual(self.app.state.query_pool.active, 0)

    async def test_authentication_before_factory(self):
        raw = body()
        for hdr in (
            {"Content-Type": "application/json"}, headers(raw[:-1]),
            headers(raw, aud="wrong"), headers(raw, exp=int(time.time()) - 20),
        ):
            response = await self.request(raw, hdr)
            self.assertEqual(response.status_code, 401)
            self.assertEqual(response.json()["code"], "unauthorized")
        self.assertEqual(self.calls, [])

    async def test_schema_and_body_limit(self):
        for raw in (b"{", body(workspace_id=str(uuid4())), body(pipeline_config={"top_k": 99})):
            response = await self.request(raw)
            self.assertEqual(response.status_code, 422)
        self.assertEqual((await self.request(b"x" * (MAX_BODY_BYTES + 1))).status_code, 413)
        hdr = headers(body()) | {"Content-Type": "text/plain"}
        self.assertEqual((await self.request(body(), hdr)).status_code, 415)
        self.assertEqual(self.calls, [])

    async def test_chunked_body_limit(self):
        async def chunks():
            yield b"x" * MAX_BODY_BYTES
            yield b"x"

        raw = b"x" * (MAX_BODY_BYTES + 1)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app),
                                     base_url="http://service") as c:
            res = await c.post(PATH, content=chunks(), headers=headers(raw))
        self.assertEqual(res.status_code, 413)
        self.assertEqual(self.calls, [])

    async def test_pre_header_errors(self):
        for code, status in (("request_conflict", 409), ("recipe_not_found", 404),
                             ("service_unavailable", 503), ("invalid_request", 422)):
            @contextmanager
            def factory(*args):
                raise StartFailure(code)
                yield
            res = await self.request(body(), app=build_app(options(), factory))
            self.assertEqual(res.status_code, status)
            self.assertEqual(res.json()["code"], code)

    async def test_post_header_error_and_provisional_token(self):
        for overrides, expected in (({"fail": True}, "llm_timeout"), ({"token": True}, "internal_error")):
            @contextmanager
            def factory(*args):
                rid = uuid4()
                yield PreparedRun(rid, events(rid, **overrides))
            res = await self.request(body(), app=build_app(options(), factory))
            data = frames(res.content)
            self.assertEqual(res.status_code, 200)
            self.assertEqual(data[-1][1:], ("error", {
                "code": expected, "message": "The answer could not be completed.",
            }))
            self.assertNotIn(b"DO NOT LEAK", res.content)
            self.assertNotIn(b"private info", res.content)
            self.assertNotIn("final", [f[1] for f in data])

    async def test_missing_terminal_fails_closed(self):
        @contextmanager
        def factory(*args):
            yield PreparedRun(uuid4(), iter(()))
        res = await self.request(body(), app=build_app(options(), factory))
        self.assertEqual(frames(res.content)[-1][1], "error")

    async def test_cleanup_failure_never_publishes_final(self):
        @contextmanager
        def factory(*args):
            rid = uuid4()
            yield PreparedRun(rid, events(rid))
            raise RuntimeError("private DB information")
        res = await self.request(body(), app=build_app(options(), factory))
        self.assertEqual(frames(res.content)[-1][1], "error")
        self.assertNotIn(b"private DB information", res.content)
        self.assertNotIn("final", [f[1] for f in frames(res.content)])

    async def test_heartbeat_does_not_use_event_id(self):
        @contextmanager
        def factory(*args):
            rid = uuid4()
            def slow():
                time.sleep(0.09)
                yield from events(rid)
            yield PreparedRun(rid, slow())
        res = await self.request(body(), app=build_app(options(), factory))
        self.assertIn(b": keep-alive", res.content)
        data = frames(res.content)
        self.assertEqual([f[0] for f in data], list(range(1, len(data) + 1)))

    async def test_stream_deadline_and_cooperative_cancel(self):
        cancelled = threading.Event()
        @contextmanager
        def factory(claims, query, cancel, deadline):
            def slow():
                cancel.wait(2)
                cancelled.set()
                yield from ()
            yield PreparedRun(uuid4(), slow())
        app = build_app(options(query_timeout=0.12), factory)
        res = await self.request(body(), app=app)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(frames(res.content)[-1][2]["code"], "deadline_exceeded")
        self.assertTrue(await asyncio.to_thread(cancelled.wait, 1))

    async def test_pre_header_deadline(self):
        cancelled = threading.Event()
        @contextmanager
        def factory(claims, query, cancel, deadline):
            cancel.wait(2)
            cancelled.set()
            raise StartFailure("deadline_exceeded")
            yield
        res = await self.request(body(), app=build_app(options(query_timeout=0.08), factory))
        self.assertEqual(res.status_code, 504)
        self.assertTrue(await asyncio.to_thread(cancelled.wait, 1))

    async def test_capacity_holds_until_worker_cleanup(self):
        entered = threading.Event()
        release = threading.Event()
        @contextmanager
        def factory(claims, query, cancel, deadline):
            rid = uuid4()
            def work():
                entered.set()
                release.wait(2)
                yield from events(rid)
            yield PreparedRun(rid, work())
        app = build_app(options(capacity=2, per_workspace=1), factory)
        first = asyncio.create_task(self.request(body(), app=app))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            response = await self.request(body(), app=app)
            self.assertEqual(response.status_code, 429)
            self.assertEqual(response.headers["retry-after"], "1")
        finally:
            release.set()
            await first

    async def test_global_cap_across_workspaces(self):
        entered, release = threading.Event(), threading.Event()
        @contextmanager
        def factory(claims, query, cancel, deadline):
            rid = uuid4()
            def work():
                entered.set()
                release.wait(2)
                yield from events(rid)
            yield PreparedRun(rid, work())
        app = build_app(options(capacity=1, per_workspace=1), factory)
        first = asyncio.create_task(self.request(body(), app=app))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            res = await self.request(body(), headers(body(), workspace=uuid4()), app=app)
            self.assertEqual(res.status_code, 429)
        finally:
            release.set()
            await first

    async def test_disconnect_holds_slot_until_actual_cleanup(self):
        entered, observed, cleanup = (threading.Event() for _ in range(3))
        @contextmanager
        def factory(claims, query, cancel, deadline):
            def work():
                entered.set()
                cancel.wait(2)
                observed.set()
                cleanup.wait(2)
                yield from ()
            yield PreparedRun(uuid4(), work())
        app = build_app(options(capacity=1, per_workspace=1), factory)
        raw = body()
        incoming = asyncio.Queue()
        await incoming.put({"type": "http.request", "body": raw, "more_body": False})
        sent = []
        async def send(msg):
            sent.append(msg)
        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": PATH, "raw_path": PATH.encode(), "query_string": b"",
            "root_path": "", "server": ("service", 80), "client": ("127.0.0.1", 10000),
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers(raw).items()],
        }
        turn = asyncio.create_task(app(scope, incoming.get, send))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            await incoming.put({"type": "http.disconnect"})
            await asyncio.wait_for(turn, 1)
            self.assertTrue(await asyncio.to_thread(observed.wait, 1))
            self.assertEqual(app.state.query_pool.active, 1)
            self.assertEqual((await self.request(raw, app=app)).status_code, 429)
        finally:
            cleanup.set()
            await asyncio.wait_for(turn, 1)
            await app.state.query_pool.shutdown(1)
        self.assertEqual(app.state.query_pool.active, 0)

    async def test_backpressure_and_stalled_socket(self):
        produced = []
        cleaned = threading.Event()
        @contextmanager
        def factory(claims, query, cancel, deadline):
            rid = uuid4()
            def work():
                for n in range(500):
                    produced.append(n)
                    yield NS(kind="step", run_id=rid, node="rewrite", status="start")
                    yield NS(kind="step", run_id=rid, node="rewrite", status="end", elapsed_ms=1)
            try:
                yield PreparedRun(rid, work())
            finally:
                cleaned.set()
        app = build_app(options(write_timeout=0.08), factory)
        raw = body()
        incoming = asyncio.Queue()
        await incoming.put({"type": "http.request", "body": raw, "more_body": False})
        async def send(msg):
            if msg["type"] == "http.response.body":
                await asyncio.sleep(10)
        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": PATH, "raw_path": PATH.encode(), "query_string": b"",
            "root_path": "", "server": ("service", 80), "client": ("127.0.0.1", 10000),
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers(raw).items()],
        }
        await asyncio.wait_for(app(scope, incoming.get, send), 1)
        self.assertTrue(await asyncio.to_thread(cleaned.wait, 1))
        self.assertLessEqual(len(produced), 2)

    async def test_body_read_deadline(self):
        app = build_app(options(body_timeout=0.05), self.app.state.query_pool.factory)
        raw = body()
        incoming = asyncio.Queue()
        sent = []
        async def send(msg):
            sent.append(msg)
        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": PATH, "raw_path": PATH.encode(), "query_string": b"",
            "root_path": "", "server": ("service", 80), "client": ("127.0.0.1", 10000),
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers(raw).items()],
        }
        await asyncio.wait_for(app(scope, incoming.get, send), 1)
        self.assertEqual(sent[0]["status"], 408)
        self.assertEqual(self.calls, [])

    async def test_shutdown_cancels_and_drains_active_producer(self):
        entered, stopped = threading.Event(), threading.Event()
        @contextmanager
        def factory(claims, query, cancel, deadline):
            def work():
                entered.set()
                cancel.wait(2)
                stopped.set()
                yield from ()
            yield PreparedRun(uuid4(), work())
        app = build_app(options(), factory)
        turn = asyncio.create_task(self.request(body(), app=app))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            await app.state.query_pool.shutdown(1)
            self.assertTrue(stopped.is_set())
            self.assertEqual(app.state.query_pool.active, 0)
            self.assertEqual((await self.request(body(), app=app)).status_code, 429)
        finally:
            await asyncio.wait_for(turn, 2)

    async def test_draining_pool_rejects_new_work(self):
        await self.app.state.query_pool.shutdown(1)
        res = await self.request(body())
        self.assertEqual(res.status_code, 429)
        self.assertEqual(self.calls, [])


class ConfigTests(unittest.TestCase):
    def settings(self, **overrides):
        return ServiceSettings(
            _env_file=None,
            **({
                "internal_jwt_secret": SECRET.decode(),
                "jwt_access_secret": "separate-test-access-token-key",
                "internal_jwt_issuer": "assay-api",
                "internal_jwt_audience": "assay-ai",
                "ai_query_capacity": 4,
                "ai_query_per_workspace": 2,
            } | overrides),
        )

    def test_secrets_redacted_and_options_valid(self):
        config = self.settings()
        opts = config.to_http_options(deadline_seconds=60)
        self.assertEqual(opts.secret, SECRET)
        self.assertNotIn(SECRET.decode(), repr(config))
        self.assertNotIn(SECRET.decode(), repr(opts))
        self.assertEqual((opts.capacity, opts.per_workspace), (4, 2))

    def test_rejects_same_or_weak_key(self):
        for overrides in ({"jwt_access_secret": SECRET.decode()},
                          {"internal_jwt_secret": "short"}):
            with self.assertRaises(SettingsError) as err:
                self.settings(**overrides).to_http_options(deadline_seconds=60)
            self.assertNotIn(SECRET.decode(), str(err.exception))

    def test_rejects_impossible_workspace_capacity(self):
        with self.assertRaises(SettingsError):
            self.settings(ai_query_capacity=1).to_http_options(deadline_seconds=60)



class SocketTests(unittest.TestCase):
    def test_uvicorn_stream_over_tcp(self):
        @contextmanager
        def factory(*args):
            rid = uuid4()
            yield PreparedRun(rid, events(rid))

        app = build_app(options(query_timeout=5), factory)
        server = uvicorn.Server(uvicorn.Config(
            app, log_level="critical", access_log=False, lifespan="on",
        ))
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(16)
            port = listener.getsockname()[1]
            thread = threading.Thread(
                target=server.run, kwargs={"sockets": [listener]}, daemon=True,
            )
            thread.start()
            try:
                until = time.monotonic() + 5
                while not server.started and thread.is_alive() and time.monotonic() < until:
                    time.sleep(0.01)
                self.assertTrue(server.started)
                raw = body()
                with httpx.Client(trust_env=False, timeout=5) as client:
                    with client.stream("POST", f"http://127.0.0.1:{port}{PATH}",
                                       content=raw, headers=headers(raw)) as response:
                        self.assertEqual(response.status_code, 200)
                        result = frames(b"".join(response.iter_bytes()))
                    self.assertEqual(result[-1][1], "final")
                    self.assertTrue(result[-1][2]["grounded"])
            finally:
                server.should_exit = True
                thread.join(5)
            self.assertFalse(thread.is_alive())


if __name__ == "__main__":
    unittest.main()
