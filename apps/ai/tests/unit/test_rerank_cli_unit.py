import json
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import psycopg
import pytest

from evalrag_ai.ingestion.errors import EmbeddingError
from evalrag_ai.retrieval import rerank_cli as cli
from evalrag_ai.retrieval.errors import InvalidQuery
from evalrag_ai.retrieval.hybrid_types import (
    HybridResult,
    HybridStats,
    RetrievedChunk,
)
from helpers.rerankers import OverlapReranker, BrokenReranker


@pytest.fixture
def cli_env(monkeypatch):
    conn = Mock()
    embedder = Mock()

    settings = SimpleNamespace(
        database_url_worker=SimpleNamespace(
            get_secret_value=lambda: "private-database-url"
        )
    )

    chunk = RetrievedChunk(
        rank=1,
        chunk_id=uuid4(),
        document_id=uuid4(),
        filename="refunds.txt",
        ordinal=0,
        content="Refunds are available within 30 days.",
        char_start=0,
        char_end=36,
        page_start=None,
        page_end=None,
        score=0.9,
    )

    hybrid = Mock()
    hybrid.retrieve.return_value = HybridResult(
        hits=[chunk],
        stats=HybridStats(
            mode="hybrid",
            candidates=50,
            vector=None,
            fts=None,
            vector_hits=1,
            fts_hits=1,
            overlap=1,
            rrf_k=60,
            elapsed_ms=10.0,
        ),
    )

    provider = Mock(return_value=embedder)
    model = Mock(return_value=OverlapReranker())
    connection = Mock(return_value=conn)

    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "setup_logging", lambda *_: None)
    monkeypatch.setattr(cli, "build_embedding_provider", provider)
    monkeypatch.setattr(cli, "CrossEncoderReranker", model)
    monkeypatch.setattr(cli, "connect", connection)
    monkeypatch.setattr(cli, "HybridRetriever", Mock(return_value=hybrid))

    return SimpleNamespace(
        conn=conn,
        hybrid=hybrid,
        provider=provider,
        model=model,
        connection=connection,
    )


def args(*extra):
    return [
        "search",
        "--workspace", str(uuid4()),
        "refunds",
        *extra,
    ]


def test_reranking_is_disabled_by_default(cli_env, capsys):
    assert cli.main(args("--json")) == 0

    data = json.loads(capsys.readouterr().out)

    assert data["stats"]["reranked"] is False
    assert data["hits"][0]["rerank_score"] is None
    cli_env.model.assert_not_called()
    cli_env.conn.close.assert_called_once()


def test_explicit_rerank_enables_model(cli_env, capsys):
    assert cli.main(args("--rerank", "--json")) == 0

    data = json.loads(capsys.readouterr().out)

    assert data["stats"]["reranked"] is True
    assert data["stats"]["model"] == "simulated-overlap"
    assert data["stats"]["scored"] == 1
    assert data["hits"][0]["rerank_score"] is not None
    cli_env.model.assert_called_once()


def test_fts_reranking_does_not_build_embedder(cli_env, capsys):
    assert cli.main(args(
        "--mode", "fts", "--rerank", "--json"
    )) == 0

    cli_env.provider.assert_not_called()
    cli_env.model.assert_called_once()


def test_offline_and_revision_are_forwarded(cli_env):
    assert cli.main(args(
        "--rerank",
        "--model", "test-model",
        "--offline",
        "--revision", "test-revision",
    )) == 0

    cli_env.model.assert_called_once_with(
        "test-model",
        local_files_only=True,
        revision="test-revision",
    )


def test_no_rerank_flag_does_not_load_model(cli_env):
    assert cli.main(args("--no-rerank")) == 0
    cli_env.model.assert_not_called()


def test_text_output_contains_timing_and_rank_details(cli_env, capsys):
    assert cli.main(args("--rerank")) == 0

    output = capsys.readouterr().out

    assert "Model initialization:" in output
    assert "Scoring:" in output
    assert "Retrieval:" in output
    assert "original_rank=1" in output
    assert "delta=+0" in output
    assert "refunds.txt" in output


def test_connection_failure_is_redacted(cli_env, capsys):
    cli_env.connection.side_effect = psycopg.OperationalError(
        "private-database-url"
    )

    assert cli.main(args()) == 2

    output = capsys.readouterr()
    assert "database operation failed" in output.err
    assert "private-database-url" not in output.err
    assert not output.out


def test_query_failure_is_redacted_and_connection_closed(cli_env, capsys):
    cli_env.hybrid.retrieve.side_effect = psycopg.Error(
        "private-query-details"
    )

    assert cli.main(args()) == 2

    output = capsys.readouterr()
    assert "database operation failed" in output.err
    assert "private-query-details" not in output.err
    cli_env.conn.close.assert_called_once()


def test_embedding_failure_is_reported(cli_env, capsys):
    cli_env.provider.side_effect = EmbeddingError(
        "private-provider-details",
        retryable=True,
    )

    assert cli.main(args()) == 2

    output = capsys.readouterr()
    assert "embedding provider failed" in output.err
    assert "private-provider-details" not in output.err
    cli_env.connection.assert_not_called()


def test_retrieval_error_is_reported(cli_env, capsys):
    cli_env.hybrid.retrieve.side_effect = InvalidQuery(
        "Invalid question."
    )

    assert cli.main(args()) == 2

    assert "Invalid question" in capsys.readouterr().err
    cli_env.conn.close.assert_called_once()


def test_model_failure_never_returns_baseline(cli_env, capsys):
    cli_env.model.return_value = BrokenReranker(
        exc=RuntimeError("private-model-details")
    )

    assert cli.main(args("--rerank", "--json")) == 2

    output = capsys.readouterr()

    assert "error:" in output.err
    assert "private-model-details" not in output.err
    assert not output.out
    cli_env.conn.close.assert_called_once()
