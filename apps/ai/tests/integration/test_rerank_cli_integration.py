"""End-to-end reranking CLI tests with PostgreSQL and simulated scoring."""

import json
from unittest.mock import Mock
from uuid import uuid4

import pytest

from evalrag_ai.db.tenant import connect
from evalrag_ai.retrieval import rerank_cli as cli

from helpers.hybrid_corpus import MODEL, corpus
from helpers.semantic import ConceptEmbeddings
from helpers.rerankers import OverlapReranker, BrokenReranker

pytestmark = pytest.mark.integration


@pytest.fixture
def cli_environment(monkeypatch, settings):
    connections = []

    def tracked_connect(url):
        conn = connect(url)
        connections.append(conn)
        return conn

    embedder_factory = Mock(
        return_value=ConceptEmbeddings(MODEL)
    )

    model_factory = Mock(
        return_value=OverlapReranker()
    )

    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "setup_logging", lambda *_: None)
    monkeypatch.setattr(cli, "connect", tracked_connect)
    monkeypatch.setattr(
        cli, "build_embedding_provider", embedder_factory
    )
    monkeypatch.setattr(
        cli, "CrossEncoderReranker", model_factory
    )

    return connections, embedder_factory, model_factory


@pytest.mark.parametrize("mode", ["vector", "fts", "hybrid"])
@pytest.mark.parametrize("enabled", [False, True])
def test_cli_against_ingested_corpus(
    corpus, cli_environment, capsys, mode, enabled
):
    connections, provider, model = cli_environment

    args = [
        "search",
        "--workspace", str(corpus.ws),
        "--config", str(corpus.cfg),
        "--mode", mode,
        "-k", "3",
        "--pool", "20",
        "--json",
        "payment gateway timed out",
    ]

    if enabled:
        args.append("--rerank")

    capsys.readouterr()

    assert cli.main(args) == 0

    data = json.loads(capsys.readouterr().out)
    stats = data["stats"]
    hits = data["hits"]

    assert stats["mode"] == mode
    assert stats["reranked"] is enabled
    assert 1 <= len(hits) <= 3
    assert [h["rank"] for h in hits] == list(
        range(1, len(hits) + 1)
    )

    if enabled:
        model.assert_called_once()
        assert stats["model"] == "simulated-overlap"
        assert stats["scored"] == stats["pool_received"]
        assert all(h["rerank_score"] is not None for h in hits)

        scores = [h["rerank_score"] for h in hits]
        assert scores == sorted(scores, reverse=True)
    else:
        model.assert_not_called()
        assert stats["scored"] == 0
        assert all(h["rerank_score"] is None for h in hits)
        assert all(h["rank_delta"] == 0 for h in hits)

    if mode == "fts":
        provider.assert_not_called()
    else:
        provider.assert_called_once()

    assert len(connections) == 1
    assert connections[0].closed


def test_model_error_after_real_retrieval(
    corpus, cli_environment, capsys
):
    connections, provider, model = cli_environment

    model.return_value = BrokenReranker(
        exc=RuntimeError("private-model-error")
    )

    capsys.readouterr()

    assert cli.main([
        "search",
        "--workspace", str(corpus.ws),
        "--mode", "fts",
        "--rerank",
        "--json",
        "payment gateway",
    ]) == 2

    output = capsys.readouterr()

    assert "error:" in output.err
    assert "private-model-error" not in output.err
    assert not output.out

    provider.assert_not_called()
    assert len(connections) == 1
    assert connections[0].closed


def test_invalid_recipe_closes_connection(
    corpus, cli_environment, capsys
):
    connections, _, model = cli_environment

    capsys.readouterr()

    assert cli.main([
        "search",
        "--workspace", str(corpus.ws),
        "--config", str(uuid4()),
        "--mode", "fts",
        "--json",
        "refund",
    ]) == 2

    output = capsys.readouterr()

    assert "error:" in output.err
    assert not output.out
    model.assert_not_called()

    assert len(connections) == 1
    assert connections[0].closed
