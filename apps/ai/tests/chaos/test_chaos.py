"""Chaos tests (slow, real subprocesses). Run with:  pytest -m chaos"""
from __future__ import annotations

import signal

import pytest
from moto.server import ThreadedMotoServer

from chaos.harness import Fleet, TERMINAL, document_text, job_states, run_chaos, wait_for_worker_idle, wait_until
from conftest import Seeder
from evalrag_ai.storage import ObjectStore, S3Settings
from helpers.env import get_env

pytestmark = [pytest.mark.integration, pytest.mark.chaos]
PORT = 4577


@pytest.fixture(scope="module")
def s3_server():
    server = ThreadedMotoServer(ip_address="127.0.0.1", port=PORT, verbose=False)
    server.start()
    yield f"http://127.0.0.1:{PORT}"
    server.stop()


@pytest.fixture()
def chaos_env(s3_server):
    store = ObjectStore(S3Settings(bucket="assay-chaos", access_key="test", secret_key="test", endpoint=s3_server, force_path_style=True))
    try:
        store._client.create_bucket(Bucket="assay-chaos")
    except Exception:
        pass  # already exists from an earlier test in this module
    env = {
        "DATABASE_URL_WORKER": get_env("DATABASE_URL_WORKER"), "S3_ENDPOINT": s3_server, "S3_BUCKET": "assay-chaos", "S3_ACCESS_KEY": "test",
        "S3_SECRET_KEY": "test", "S3_FORCE_PATH_STYLE": "true", "EMBEDDING_PROVIDER": "fake", "EMBEDDING_MODEL": "fake-model",
        "HEARTBEAT_INTERVAL_SECONDS": "0.5", "STALE_JOB_SECONDS": "3", "REAPER_INTERVAL_SECONDS": "1", "RETRY_BASE_SECONDS": "0.2",
        "RETRY_MAX_SECONDS": "1", "WORKER_POLL_INTERVAL_SECONDS": "0.2", "SHUTDOWN_GRACE_SECONDS": "30", "CHAOS_EMBED_DELAY": "0.4",
    }
    return store, env


@pytest.fixture()
def seeder(owner, chaos_env):
    s = Seeder(owner, chaos_env[0])
    yield s
    s.cleanup()


def test_killing_workers_at_random_points_loses_nothing_and_duplicates_nothing(seeder, chaos_env):
    store, env = chaos_env
    result = run_chaos(seeder, store, env, docs=6, rounds=4, log=lambda m: print(m))
    print(result)
    assert result["problems"] == []
    assert result["kills"] >= 1 and result["retried_jobs"] >= 1  # a job really was interrupted and recovered


def test_sigterm_when_idle_exits_cleanly_and_quickly(seeder, chaos_env):
    store, env = chaos_env
    t = seeder.tenant()
    fleet = Fleet(env, [str(t.ws)])
    p = fleet.start("idle", LOG_LEVEL="INFO", CHAOS_REPORT_IDLE="1")
    try:
        started = wait_for_worker_idle(p)
        assert p.poll() is None
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=10) == 0
        out = started + p.stdout.buffer.read()
        assert b"shutdown requested" in out and b"worker stopped" in out
    finally:
        fleet.stop_all()


def test_sigterm_during_a_job_lets_it_finish_then_exits(seeder, chaos_env, owner):
    store, env = chaos_env
    t = seeder.tenant()
    doc, job = seeder.document(t, document_text(1))
    fleet = Fleet(env, [str(t.ws)])
    p = fleet.start("drain", CHAOS_EMBED_DELAY="1.5")
    assert wait_until(lambda: job_states(owner, [job])[0]["status"] == "running", 15)
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=30) == 0
    assert job_states(owner, [job])[0]["status"] == "succeeded"  # drained, not dropped


def test_sigterm_after_grace_releases_the_job_for_another_worker(seeder, chaos_env, owner):
    store, env = chaos_env
    t = seeder.tenant()
    doc, job = seeder.document(t, document_text(2))
    fleet = Fleet(env, [str(t.ws)])
    p = fleet.start("impatient", CHAOS_EMBED_DELAY="2.0", SHUTDOWN_GRACE_SECONDS="0.3")
    assert wait_until(lambda: job_states(owner, [job])[0]["status"] == "running", 15)
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=30) == 0
    j = job_states(owner, [job])[0]
    assert j["status"] == "queued" and j["attempts"] == 0 and j["locked_by"] is None  # released; the attempt was not used
    fleet.start("next")
    assert wait_until(lambda: job_states(owner, [job])[0]["status"] == "succeeded", 30)
    fleet.stop_all()
