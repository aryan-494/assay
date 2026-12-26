"""Database-backed benchmark CLI tests using simulated rerankers."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evalrag_ai.db.tenant import connect, tenant_tx
from evalrag_ai.retrieval.hybrid import HybridRetriever
from helpers.hybrid_corpus import MODEL, corpus
from helpers.semantic import ConceptEmbeddings
from helpers.rerankers import OverlapReranker, BrokenReranker

pytestmark = pytest.mark.integration


@pytest.fixture
def script():
    path = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "rerank_check.py"
    )

    spec = importlib.util.spec_from_file_location(
        "day9_benchmark_integration", path
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


@pytest.fixture
def cases_file(corpus, worker_conn, tmp_path):
    with tenant_tx(worker_conn, corpus.ws):
        row = worker_conn.execute(
            """
            SELECT id
            FROM documents
            WHERE workspace_id = %s
              AND filename = %s
              AND deleted_at IS NULL
            """,
            (corpus.ws, "payment-error.txt"),
        ).fetchone()

    assert row is not None

    path = tmp_path / "cases.json"

    path.write_text(json.dumps([
        {
            "question": "refund",
            "relevant": ["refunds.txt"],
        },
        {
            "question": "payment gateway timed out",
            "relevant_document_ids": [str(row["id"])],
        },
    ]))

    return path


@pytest.fixture
def environment(script, settings, monkeypatch):
    connections = []
    retrievals = []

    def tracked_connect(url):
        conn = connect(url)
        connections.append(conn)
        return conn

    def tracked_hybrid(conn, embedder):
        retriever = HybridRetriever(conn, embedder)
        retrieve = Mock(wraps=retriever.retrieve)
        retrievals.append(retrieve)

        return SimpleNamespace(retrieve=retrieve)

    provider = Mock(return_value=ConceptEmbeddings(MODEL))
    scorer = OverlapReranker()
    model = Mock(return_value=scorer)

    monkeypatch.setattr(script, "load_settings", lambda: settings)
    monkeypatch.setattr(script, "setup_logging", lambda *_: None)
    monkeypatch.setattr(script, "connect", tracked_connect)
    monkeypatch.setattr(script, "HybridRetriever", tracked_hybrid)
    monkeypatch.setattr(script, "build_embedding_provider", provider)
    monkeypatch.setattr(script, "CrossEncoderReranker", model)

    return SimpleNamespace(
        connections=connections,
        retrievals=retrievals,
        provider=provider,
        model=model,
        scorer=scorer,
    )


@pytest.mark.parametrize("mode", ["vector", "fts", "hybrid"])
def test_complete_benchmark(
    script, corpus, cases_file, environment, capsys, mode
):
    capsys.readouterr()

    assert script.main([
        "--workspace", str(corpus.ws),
        "--config", str(corpus.cfg),
        "--cases", str(cases_file),
        "--mode", mode,
        "-k", "3",
        "--pool", "20",
        "--json",
    ]) == 0

    report = json.loads(capsys.readouterr().out)

    assert report["case_count"] == 2
    assert report["mode"] == mode
    assert report["comparison"] == "shared_candidate_pool"
    assert report["model"] == "simulated-overlap"

    baseline = report["scores"]["baseline"]
    reranked = report["scores"]["rerank"]

    assert len(baseline["ranks"]) == 2
    assert len(reranked["ranks"]) == 2

    for arm in (baseline, reranked):
        assert 0 <= arm["hit_at_1"] <= 1
        assert 0 <= arm["hit_at_k"] <= 1
        assert 0 <= arm["mrr"] <= 1
        assert arm["mean_ms"] >= 0

    # Both arms must share exactly one retrieval per question.
    assert len(environment.retrievals) == 1
    assert environment.retrievals[0].call_count == 2

    assert baseline["mean_retrieval_ms"] == (
        reranked["mean_retrieval_ms"]
    )

    assert baseline["mean_rerank_ms"] == 0
    assert reranked["mean_scoring_ms"] >= 0
    assert len(environment.scorer.seen) == 2

    if mode == "fts":
        environment.provider.assert_not_called()
    else:
        environment.provider.assert_called_once()

    assert len(environment.connections) == 1
    assert environment.connections[0].closed


def test_benchmark_failure_does_not_publish_partial_metrics(
    script, corpus, cases_file, environment, capsys
):
    environment.model.return_value = BrokenReranker(
        exc=RuntimeError("private-model-details")
    )

    capsys.readouterr()

    assert script.main([
        "--workspace", str(corpus.ws),
        "--cases", str(cases_file),
        "--mode", "fts",
        "--json",
    ]) == 2

    output = capsys.readouterr()

    assert "error:" in output.err
    assert "private-model-details" not in output.err
    assert not output.out

    assert len(environment.connections) == 1
    assert environment.connections[0].closed
