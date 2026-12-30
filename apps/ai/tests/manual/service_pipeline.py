"""Opt-in HTTP + real PostgreSQL + the actual Day 12 verified pipeline."""

import asyncio
import hashlib
import json
import threading
import time
from contextlib import contextmanager
from uuid import uuid4

import httpx
import jwt
import pytest

from evalrag_ai.agent import AnswerPipeline, runs
from evalrag_ai.agent.agentic_limits import AgenticLimits
from evalrag_ai.agent.config import GenerationSettings
from evalrag_ai.agent.verification import VerifyLimits
from evalrag_ai.db.tenant import connect, tenant_tx
from evalrag_ai.service.config import ServiceSettings
from evalrag_ai.service.http import HttpOptions, build_app
from evalrag_ai.service.runner import PipelineRunner
from helpers.agent_chat import RoutedChat, grade_first, label, rewrite, verdicts
from helpers.agent_retriever import RecordingRetriever
from helpers.hybrid_corpus import corpus  # noqa: F401

pytestmark = pytest.mark.integration
SECRET = b"test-only-private-service-secret-00000"
PATH = "/internal/v1/query/stream"
Q = "Why did the payment gateway time out?"
GOOD = "Error E-4417 means the payment gateway timed out [1]."
BAD = GOOD + " It also charges a fee of 40 dollars [1]."


def script(**extra):
    return dict(
        {"classify": [label("in_scope")],
         "rewrite": [rewrite("payment gateway timeout cause")],
         "grade": [grade_first(1)],
         "generate": [GOOD],
         "verify": [verdicts("supported")]},
        **extra,
    )


def signed(corpus, rid=None, recipe=None):
    rid = rid or uuid4()
    raw = json.dumps({
        "question": Q, "conversation": [],
        "index_config_id": str(recipe or corpus.cfg),
        "pipeline_config": {"top_k": 3},
    }).encode()
    now = int(time.time())
    token = jwt.encode({
        "iss": "assay-api", "aud": "assay-ai", "iat": now, "exp": now + 60,
        "wid": str(corpus.ws), "uid": str(corpus.user), "rid": str(rid),
        "bh": hashlib.sha256(raw).hexdigest(),
    }, SECRET, algorithm="HS256", headers={"typ": "JWT"})
    return rid, raw, {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}


def wire(response):
    records = []
    for record in response.text.strip().split("\n\n"):
        if record.startswith(":"):
            continue
        lines = record.split("\n")
        records.append((lines[1][7:], json.loads(lines[2][6:])))
    return records


async def post(app, raw, headers):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://service") as client:
        return await client.post(PATH, content=raw, headers=headers)


def call(app, raw, headers):
    return asyncio.run(post(app, raw, headers))


def make_app(settings, llm, *, verify=True):
    @contextmanager
    def factory():
        conn = connect(settings.database_url_worker.get_secret_value())
        try:
            yield AnswerPipeline(
                conn, RecordingRetriever(conn), llm,
                agentic=AgenticLimits(),
                verify=VerifyLimits() if verify else None,
            )
        finally:
            conn.close()
    return build_app(HttpOptions(SECRET), PipelineRunner(factory))


def persisted(conn, corpus, run_id):
    with tenant_tx(conn, corpus.ws):
        run = conn.execute("SELECT * FROM query_runs WHERE id = %s", (run_id,)).fetchone()
        calls = conn.execute("SELECT purpose FROM llm_calls WHERE run_id = %s ORDER BY id",
                             (run_id,)).fetchall()
    return run, [row["purpose"] for row in calls]


def test_grounded_answer_and_duplicate_request(settings, corpus, worker_conn):
    llm = RoutedChat(**script())
    app = make_app(settings, llm)
    rid, raw, headers = signed(corpus)
    res = call(app, raw, headers)
    assert res.status_code == 200
    records = wire(res)
    expected = runs.run_id_for(corpus.ws, rid)
    assert records[0] == ("run.started", {"runId": str(expected), "cache": "none"})
    assert records[-1][0] == "final"
    assert records[-1][1]["answer"] == GOOD
    assert records[-1][1]["grounded"] is True
    assert [c["filename"] for c in records[-1][1]["citations"]] == ["payment-error.txt"]
    assert "token" not in [name for name, _ in records]
    run, calls = persisted(worker_conn, corpus, expected)
    assert run["status"] == "succeeded"
    assert run["grounded"] is True
    assert calls == ["classify", "rewrite", "grade", "generate", "verify"]
    _, raw, headers = signed(corpus, rid=rid)
    duplicate = call(app, raw, headers)
    assert duplicate.status_code == 409
    assert duplicate.json()["code"] == "request_conflict"
    assert llm.purposes() == calls


def test_foreign_and_missing_recipe_indistinguishable(settings, corpus, seed, worker_conn):
    llm = RoutedChat()
    app = make_app(settings, llm)
    other = seed.tenant()
    for recipe in (other.cfg, uuid4()):
        rid, raw, headers = signed(corpus, recipe=recipe)
        res = call(app, raw, headers)
        assert res.status_code == 404
        assert res.json()["code"] == "recipe_not_found"
        assert persisted(worker_conn, corpus, runs.run_id_for(corpus.ws, rid))[0] is None
    assert llm.calls == []


def test_unverified_pipeline_cannot_be_exposed(settings, corpus, worker_conn):
    llm = RoutedChat()
    app = make_app(settings, llm, verify=False)
    rid, raw, headers = signed(corpus)
    res = call(app, raw, headers)
    assert res.status_code == 503
    assert llm.calls == []
    assert persisted(worker_conn, corpus, runs.run_id_for(corpus.ws, rid))[0] is None


def test_bad_draft_never_leaves_service(settings, corpus, worker_conn):
    llm = RoutedChat(**script(
        generate=[BAD, GOOD],
        verify=[verdicts("supported", "unsupported"), verdicts("supported")],
    ))
    app = make_app(settings, llm)
    rid, raw, headers = signed(corpus)
    res = call(app, raw, headers)
    assert res.status_code == 200
    assert "fee of 40 dollars" not in res.text
    final = wire(res)[-1]
    assert final[0] == "final"
    assert final[1]["answer"] == GOOD
    assert final[1]["regenerations"] == 1
    run, calls = persisted(worker_conn, corpus, runs.run_id_for(corpus.ws, rid))
    assert run["status"] == "succeeded"
    assert run["regenerations"] == 1
    assert calls.count("verify") == calls.count("generate") == 2


def test_disconnect_cancels_actual_run(settings, corpus, worker_conn):
    entered, release = threading.Event(), threading.Event()

    def on_call(purpose, request):
        if purpose == "classify":
            entered.set()
            if not release.wait(5):
                raise RuntimeError("Test did not release model")

    llm = RoutedChat(on_call=on_call, **script())
    app = make_app(settings, llm)
    rid, raw, headers = signed(corpus)

    async def scenario():
        incoming = asyncio.Queue()
        await incoming.put({"type": "http.request", "body": raw, "more_body": False})
        async def send(msg):
            pass
        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": PATH, "raw_path": PATH.encode(), "query_string": b"",
            "root_path": "", "server": ("service", 80), "client": ("127.0.0.1", 10000),
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        }
        turn = asyncio.create_task(app(scope, incoming.get, send))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            await incoming.put({"type": "http.disconnect"})
            await asyncio.wait_for(turn, 2)
            assert app.state.query_pool.active == 1
        finally:
            release.set()
            await asyncio.wait_for(turn, 2)
            await app.state.query_pool.shutdown(5)
        assert app.state.query_pool.active == 0

    asyncio.run(scenario())
    run, calls = persisted(worker_conn, corpus, runs.run_id_for(corpus.ws, rid))
    assert run["status"] == "failed"
    assert run["error"] == "cancelled"
    assert run["answer"] is None
    assert llm.purposes() == ["classify"]
    assert "generate" not in calls


def test_production_app_factory_with_actual_fts(settings, corpus, worker_conn, monkeypatch):
    # Same factory Uvicorn uses. Only provider network I/O is scripted.
    from evalrag_ai import main

    llm = RoutedChat(**script())
    monkeypatch.setattr(main, "setup_logging", lambda _: None)
    monkeypatch.setattr(main, "load_settings", lambda: settings)
    monkeypatch.setattr(main, "load_generation_settings", lambda: GenerationSettings(
        _env_file=None, llm_model="scripted-v1", agent_utility_model=None,
        judge_model=None, answer_deadline_seconds=60,
    ))
    monkeypatch.setattr(main, "load_service_settings", lambda: ServiceSettings(
        _env_file=None, internal_jwt_secret=SECRET.decode(), ai_retrieval_mode="fts",
        internal_jwt_issuer="assay-api", internal_jwt_audience="assay-ai",
        ai_query_capacity=4, ai_query_per_workspace=2,
    ))
    monkeypatch.setattr(main, "build_chat_model", lambda _: llm)
    app = main.create_app()
    rid, raw, headers = signed(corpus)
    res = call(app, raw, headers)
    assert res.status_code == 200
    final = wire(res)[-1]
    assert final[0] == "final"
    assert final[1]["grounded"] is True
    assert final[1]["answer"] == GOOD
    run, calls = persisted(worker_conn, corpus, runs.run_id_for(corpus.ws, rid))
    assert run["status"] == "succeeded"
    assert run["pipeline_config"]["retrieval"]["mode"] == "fts"
    assert calls == ["classify", "rewrite", "grade", "generate", "verify"]
