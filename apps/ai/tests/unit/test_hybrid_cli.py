import json
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import psycopg
import pytest

from evalrag_ai.ingestion.errors import EmbeddingError
from evalrag_ai.retrieval import hybrid_cli as cli
from evalrag_ai.retrieval.errors import InvalidQuery
from evalrag_ai.retrieval.hybrid_types import HybridResult, HybridStats

@pytest.fixture()
def cli_env(monkeypatch):
    conn = Mock()

    settings = SimpleNamespace(
        database_url_worker=SimpleNamespace(
            get_secret_value=lambda: "test-dsn"
        )
    )

    provider = Mock(return_value=object())
    retrieve = Mock()

    constructor = Mock(
        return_value=SimpleNamespace(retrieve=retrieve)
    )

    load_settings = Mock(return_value=settings)

    monkeypatch.setattr(cli, "load_settings", load_settings)
    monkeypatch.setattr(cli, "setup_logging", lambda _: None)
    monkeypatch.setattr(cli, "connect", Mock(return_value=conn))
    monkeypatch.setattr(cli, "build_embedding_provider", provider)
    monkeypatch.setattr(cli, "HybridRetriever", constructor)

    return SimpleNamespace(
        conn=conn,
        provider=provider,
        retrieve=retrieve,
        constructor=constructor,
        load_settings=load_settings,
    )

def empty_result(mode):
    return HybridResult(
        hits=[],
        stats=HybridStats(
            mode=mode,
            candidates=50,
            vector=None,
            fts=None,
            vector_hits=0,
            fts_hits=0,
            overlap=0,
            rrf_k=None,
            elapsed_ms=1.0,
        ),
    )

def args(*extra):
    return [
        "search",
        "--workspace",
        str(uuid4()),
        *extra,
        "refund purchase",
    ]

def test_fts_json_output_needs_no_embedding_provider(cli_env, capsys):
    cli_env.retrieve.return_value = empty_result("fts")

    assert cli.main(args("--mode", "fts", "--json")) == 0

    payload = json.loads(capsys.readouterr().out)

    assert payload["stats"]["mode"] == "fts"
    assert payload["hits"] == []

    cli_env.provider.assert_not_called()
    cli_env.constructor.assert_called_once_with(cli_env.conn, None)
    cli_env.conn.close.assert_called_once()

def test_default_mode_is_hybrid(cli_env, capsys):
    cli_env.retrieve.return_value = empty_result("hybrid")

    assert cli.main(args()) == 0

    assert "[hybrid]" in capsys.readouterr().out
    assert cli_env.retrieve.call_args.kwargs["mode"] == "hybrid"

    cli_env.provider.assert_called_once()
    cli_env.conn.close.assert_called_once()

def test_provider_failure_is_reported_and_connection_closed(
    cli_env, capsys
):
    cli_env.retrieve.side_effect = EmbeddingError(
        "provider unavailable"
    )

    assert cli.main(args()) == 2
    assert "provider unavailable" in capsys.readouterr().err

    cli_env.conn.close.assert_called_once()

def test_connection_error_does_not_leak_details(
    cli_env, monkeypatch, capsys
):
    monkeypatch.setattr(
        cli,
        "connect",
        Mock(
            side_effect=psycopg.OperationalError(
                "password=secret-test-value"
            )
        ),
    )

    assert cli.main(args()) == 1

    error = capsys.readouterr().err

    assert "could not connect" in error
    assert "secret-test-value" not in error

def test_query_error_is_redacted_and_connection_closed(
    cli_env, capsys
):
    cli_env.retrieve.side_effect = psycopg.DatabaseError(
        "internal secret-test-value"
    )

    assert cli.main(args()) == 2

    error = capsys.readouterr().err

    assert "database query failed" in error
    assert "secret-test-value" not in error

    cli_env.conn.close.assert_called_once()

def test_retrieval_error_is_reported(cli_env, capsys):
    cli_env.retrieve.side_effect = InvalidQuery("invalid top_k")

    assert cli.main(args()) == 2
    assert "invalid top_k" in capsys.readouterr().err

    cli_env.conn.close.assert_called_once()

def test_invalid_mode_rejected_before_loading_settings(cli_env):
    with pytest.raises(SystemExit) as exc:
        cli.main(args("--mode", "invalid"))

    assert exc.value.code == 2
    cli_env.load_settings.assert_not_called()
