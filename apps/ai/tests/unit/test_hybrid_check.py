import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import psycopg
import pytest

from evalrag_ai.ingestion.errors import EmbeddingError
from evalrag_ai.retrieval.errors import InvalidQuery
from evalrag_ai.retrieval.hybrid_eval import ModeScore


@pytest.fixture(scope="module")
def script():
    path = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "hybrid_check.py"
    )

    spec = importlib.util.spec_from_file_location(
        "hybrid_check_test_module",
        path,
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


@pytest.fixture()
def env(script, monkeypatch, tmp_path):
    conn = Mock()
    provider = Mock(return_value=object())
    evaluate = Mock()

    settings = SimpleNamespace(
        database_url_worker=SimpleNamespace(
            get_secret_value=lambda: "test-dsn"
        )
    )

    load_settings = Mock(return_value=settings)
    connect = Mock(return_value=conn)

    monkeypatch.setattr(script, "load_settings", load_settings)
    monkeypatch.setattr(script, "connect", connect)
    monkeypatch.setattr(script, "build_embedding_provider", provider)
    monkeypatch.setattr(script, "HybridRetriever", Mock())
    monkeypatch.setattr(script, "evaluate", evaluate)

    cases = tmp_path / "cases.json"

    cases.write_text(json.dumps([
        {"question": "refund", "relevant": ["refunds.txt"]}
    ]))

    return SimpleNamespace(
        conn=conn,
        provider=provider,
        evaluate=evaluate,
        load_settings=load_settings,
        connect=connect,
        cases=cases,
    )


def score(mode):
    return ModeScore(
        mode=mode,
        hit_at_1=1.0,
        hit_at_k=1.0,
        mrr=1.0,
        ranks=[1],
        mean_elapsed_ms=10.0,
    )


def args(env, *extra):
    return [
        "--workspace", str(uuid4()),
        "--cases", str(env.cases),
        *extra,
    ]


def test_fts_only_json_needs_no_provider(script, env, capsys):
    env.evaluate.return_value = {"fts": score("fts")}

    assert script.main(args(
        env,
        "--modes", "fts",
        "--candidates", "25",
        "--json",
    )) == 0

    result = json.loads(capsys.readouterr().out)

    assert result["case_count"] == 1
    assert result["candidates"] == 25
    assert result["scores"]["fts"]["mrr"] == 1.0

    env.provider.assert_not_called()
    env.conn.close.assert_called_once()

    assert env.evaluate.call_args.kwargs["candidates"] == 25


def test_default_comparison_reports_all_modes(script, env, capsys):
    env.evaluate.return_value = {
        mode: score(mode)
        for mode in ("vector", "fts", "hybrid")
    }

    assert script.main(args(env)) == 0

    output = capsys.readouterr().out

    assert "MRR@3" in output
    assert "mean ms" in output
    assert "hybrid" in output

    env.provider.assert_called_once()
    env.conn.close.assert_called_once()


def test_invalid_cases_stop_before_database_connection(
    script, env, capsys
):
    env.cases.write_text("[]")

    assert script.main(args(env)) == 2

    assert "non-empty" in capsys.readouterr().err

    env.load_settings.assert_not_called()
    env.connect.assert_not_called()


def test_embedding_failure_is_reported(script, env, capsys):
    env.evaluate.side_effect = EmbeddingError(
        "embedding provider unavailable"
    )

    assert script.main(args(env)) == 2

    assert "embedding provider unavailable" in capsys.readouterr().err
    env.conn.close.assert_called_once()


def test_database_query_failure_is_redacted(script, env, capsys):
    env.evaluate.side_effect = psycopg.DatabaseError(
        "secret-test-value"
    )

    assert script.main(args(env)) == 2

    error = capsys.readouterr().err

    assert "database query failed" in error
    assert "secret-test-value" not in error

    env.conn.close.assert_called_once()


def test_connection_failure_is_redacted(script, env, capsys):
    env.connect.side_effect = psycopg.OperationalError(
        "secret-test-value"
    )

    assert script.main(args(env)) == 2

    error = capsys.readouterr().err

    assert "could not connect" in error
    assert "secret-test-value" not in error

    env.conn.close.assert_not_called()


def test_invalid_evaluation_options_are_reported(
    script, env, capsys
):
    env.evaluate.side_effect = InvalidQuery("invalid candidates")

    assert script.main(args(env)) == 2

    assert "invalid candidates" in capsys.readouterr().err
    env.conn.close.assert_called_once()
