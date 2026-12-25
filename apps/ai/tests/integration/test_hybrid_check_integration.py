"""End-to-end evaluation command with document-ID relevance labels."""

import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from evalrag_ai.db.tenant import tenant_tx
from helpers.hybrid_corpus import MODEL, corpus
from helpers.semantic import ConceptEmbeddings

pytestmark = pytest.mark.integration


def test_evaluation_command_against_real_corpus(
    corpus,
    settings,
    worker_conn,
    monkeypatch,
    tmp_path,
    capsys,
):
    path = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "hybrid_check.py"
    )

    spec = importlib.util.spec_from_file_location(
        "hybrid_check_integration_module",
        path,
    )

    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    with tenant_tx(worker_conn, corpus.ws):
        document_id = worker_conn.execute(
            """
            SELECT id
            FROM documents
            WHERE workspace_id = %s AND filename = %s
            """,
            (corpus.ws, "refunds.txt"),
        ).fetchone()["id"]

    cases = tmp_path / "cases.json"

    cases.write_text(json.dumps([
        {
            "question": "refund purchase",
            "relevant_document_ids": [str(document_id)],
        }
    ]))

    monkeypatch.setattr(
        script,
        "load_settings",
        lambda: settings,
    )

    monkeypatch.setattr(
        script,
        "build_embedding_provider",
        Mock(return_value=ConceptEmbeddings(MODEL)),
    )

    code = script.main([
        "--workspace", str(corpus.ws),
        "--cases", str(cases),
        "-k", "3",
        "--json",
    ])

    assert code == 0

    result = json.loads(capsys.readouterr().out)

    assert result["case_count"] == 1

    assert set(result["scores"]) == {
        "vector",
        "fts",
        "hybrid",
    }

    for score in result["scores"].values():
        assert score["hit_at_1"] == 1.0
        assert score["mrr"] == 1.0
        assert score["ranks"] == [1]
        assert score["mean_elapsed_ms"] >= 0
