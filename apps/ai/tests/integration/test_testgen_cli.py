from __future__ import annotations

import json

import pytest

from evalrag_ai.testgen import cli
from helpers.testgen_env import PolicyLLM, make_tenant, run_generation

pytestmark = pytest.mark.integration


def test_cli_enqueue_and_status(seed, settings, s3, owner, worker_conn, capsys, monkeypatch):
    t, _ = make_tenant(seed, settings, s3)
    monkeypatch.setenv("S3_BUCKET", "b"); monkeypatch.setenv("S3_ACCESS_KEY", "k"); monkeypatch.setenv("S3_SECRET_KEY", "s")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing"); monkeypatch.setenv("EMBEDDING_MODEL", "hash-test")
    from helpers.env import get_env

    monkeypatch.setenv("DATABASE_URL_WORKER", get_env("DATABASE_URL_WORKER"))
    assert cli.main(["enqueue", "--workspace", str(t.ws), "--user", str(t.user), "--name", "cli-ds", "--index-config", str(t.cfg), "--target", "5"]) == 0
    enq = json.loads(capsys.readouterr().out)
    assert enq["createdJob"] is True
    assert cli.main(["enqueue", "--workspace", str(t.ws), "--user", str(t.user), "--name", "cli-ds", "--index-config", str(t.cfg)]) == 0
    assert json.loads(capsys.readouterr().out)["createdJob"] is False
    assert cli.main(["enqueue", "--workspace", str(t.ws), "--user", str(t.user), "--name", "x", "--index-config", str(t.cfg), "--target", "0"]) == 2
    assert cli.main(["status", "--workspace", str(t.ws), "--name", "cli-ds"]) == 0
    assert json.loads(capsys.readouterr().out)["jobs"][0]["status"] == "queued"


def test_cli_dedup_report_runs_on_generated_cases(seed, settings, s3, owner, worker_conn, capsys, monkeypatch):
    t, _ = make_tenant(seed, settings, s3)
    run_generation(owner, worker_conn, settings, s3, t, PolicyLLM(owner=owner), name="rep")
    from helpers.env import get_env

    for k, v in {"S3_BUCKET": "b", "S3_ACCESS_KEY": "k", "S3_SECRET_KEY": "s", "EMBEDDING_PROVIDER": "hashing", "EMBEDDING_MODEL": "hash-test", "DATABASE_URL_WORKER": get_env("DATABASE_URL_WORKER")}.items():
        monkeypatch.setenv(k, v)
    assert cli.main(["dedup-report", "--workspace", str(t.ws), "--name", "rep", "--top", "2"]) == 0
    out = capsys.readouterr().out
    assert '"questions": 12' in out and "nearestNeighbourHistogram" in out
