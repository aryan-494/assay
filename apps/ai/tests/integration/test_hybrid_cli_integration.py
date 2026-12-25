"""CLI smoke tests against a real ingested PostgreSQL corpus."""

import json
from unittest.mock import Mock

import pytest

from evalrag_ai.retrieval import hybrid_cli
from helpers.hybrid_corpus import MODEL, corpus
from helpers.semantic import ConceptEmbeddings

pytestmark = pytest.mark.integration

@pytest.mark.parametrize("mode", ["vector", "fts", "hybrid"])
def test_cli_search_against_ingested_corpus(
    corpus,
    settings,
    monkeypatch,
    capsys,
    mode,
):
    provider = Mock(return_value=ConceptEmbeddings(MODEL))

    monkeypatch.setattr(
        hybrid_cli,
        "load_settings",
        lambda: settings,
    )

    monkeypatch.setattr(
        hybrid_cli,
        "build_embedding_provider",
        provider,
    )

    monkeypatch.setattr(
        hybrid_cli,
        "setup_logging",
        lambda _: None,
    )

    code = hybrid_cli.main([
        "search",
        "--workspace",
        str(corpus.ws),
        "--mode",
        mode,
        "-k",
        "1",
        "--json",
        "refund purchase",
    ])

    assert code == 0

    response = json.loads(capsys.readouterr().out)

    assert response["stats"]["mode"] == mode
    assert response["hits"][0]["filename"] == "refunds.txt"

    if mode == "fts":
        provider.assert_not_called()
    else:
        provider.assert_called_once()
