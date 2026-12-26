import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import psycopg
import pytest

from evalrag_ai.ingestion.errors import EmbeddingError
from evalrag_ai.retrieval.rerank import RerankError
from evalrag_ai.retrieval.rerank_eval import RerankScore


@pytest.fixture
def script():
    path = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "rerank_check.py"
    )

    spec = importlib.util.spec_from_file_location(
        "day9_rerank_check", path
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


@pytest.fixture
def cases_file(tmp_path):
    path = tmp_path / "cases.json"

    path.write_text(json.dumps([
        {
            "question": "How do refunds work?",
            "relevant": ["refunds.txt"],
        },
        {
            "question": "What is the payment error?",
            "relevant_document_ids": [str(uuid4())],
        },
    ]))

    return path


@pytest.fixture
def environment(script, monkeypatch):
    conn = Mock()

    settings = SimpleNamespace(
        database_url_worker=SimpleNamespace(
            get_secret_value=lambda: "private-db-url"
        )
    )

    def score(label):
        return RerankScore(
            label=label,
            hit_at_1=1.0,
            hit_at_k=1.0,
            mrr=1.0,
            mean_ms=12.0,
            mean_retrieval_ms=10.0,
            mean_rerank_ms=2.0,
            mean_scoring_ms=1.0,
            total_model_init_ms=0.0,
            model_init_ms_by_case=[0.0, 0.0],
            ranks=[1, 1],
        )

    evaluate = Mock(return_value={
        "baseline": score("baseline"),
        "rerank": score("rerank"),
    })

    model = Mock(return_value=SimpleNamespace(
        model_id="simulated-test-model"
    ))

    provider = Mock(return_value=Mock())
    connection = Mock(return_value=conn)

    monkeypatch.setattr(script, "load_settings", lambda: settings)
    monkeypatch.setattr(script, "setup_logging", lambda *_: None)
    monkeypatch.setattr(script, "build_embedding_provider", provider)
    monkeypatch.setattr(script, "CrossEncoderReranker", model)
    monkeypatch.setattr(script, "connect", connection)
    monkeypatch.setattr(script, "HybridRetriever", Mock())
    monkeypatch.setattr(script, "RerankingRetriever", Mock())
    monkeypatch.setattr(script, "evaluate_rerank", evaluate)

    return SimpleNamespace(
        conn=conn,
        evaluate=evaluate,
        model=model,
        provider=provider,
        connection=connection,
    )


def args(cases_file, *extra):
    return [
        "--workspace", str(uuid4()),
        "--cases", str(cases_file),
        *extra,
    ]


def test_json_report(script, cases_file, environment, capsys):
    assert script.main(args(cases_file, "--json")) == 0

    report = json.loads(capsys.readouterr().out)

    assert report["comparison"] == "shared_candidate_pool"
    assert report["case_count"] == 2
    assert report["model"] == "simulated-test-model"
    assert report["scores"]["rerank"]["mrr"] == 1.0
    environment.conn.close.assert_called_once()


def test_filename_and_uuid_labels_are_preserved(
    script, cases_file, environment
):
    assert script.main(args(cases_file)) == 0

    cases = environment.evaluate.call_args.args[2]

    assert cases[0].relevant == {"refunds.txt"}
    assert len(cases[1].relevant_document_ids) == 1


def test_fts_does_not_need_embedding_provider(
    script, cases_file, environment
):
    assert script.main(args(
        cases_file, "--mode", "fts"
    )) == 0

    environment.provider.assert_not_called()
    environment.model.assert_called_once()


def test_model_options_are_forwarded(
    script, cases_file, environment
):
    assert script.main(args(
        cases_file,
        "--model", "test-model",
        "--revision", "test-commit",
        "--offline",
    )) == 0

    environment.model.assert_called_once_with(
        "test-model",
        local_files_only=True,
        revision="test-commit",
    )


def test_evaluation_options_are_forwarded(
    script, cases_file, environment
):
    config = uuid4()

    assert script.main(args(
        cases_file,
        "--config", str(config),
        "--mode", "vector",
        "-k", "4",
        "--pool", "25",
        "--candidates", "80",
    )) == 0

    kwargs = environment.evaluate.call_args.kwargs

    assert kwargs["mode"] == "vector"
    assert kwargs["k"] == 4
    assert kwargs["pool"] == 25
    assert kwargs["candidates"] == 80
    assert kwargs["index_config_id"] == config


@pytest.mark.parametrize("options", [
    ("-k", "0"),
    ("--pool", "201"),
    ("--candidates", "-1"),
])
def test_invalid_options_stop_before_connection(
    script, cases_file, environment, options
):
    assert script.main(args(cases_file, *options)) == 2

    environment.connection.assert_not_called()
    environment.model.assert_not_called()


def test_invalid_cases_stop_before_connection(
    script, cases_file, environment
):
    cases_file.write_text("invalid json")

    assert script.main(args(cases_file)) == 2

    environment.connection.assert_not_called()
    environment.model.assert_not_called()


def test_model_failure_is_reported(
    script, cases_file, environment, capsys
):
    environment.evaluate.side_effect = RerankError(
        "The reranker failed."
    )

    assert script.main(args(cases_file, "--json")) == 2

    output = capsys.readouterr()
    assert "The reranker failed" in output.err
    assert not output.out

    environment.conn.close.assert_called_once()


def test_embedding_failure_is_redacted(
    script, cases_file, environment, capsys
):
    environment.provider.side_effect = EmbeddingError(
        "private-provider-details",
        retryable=True,
    )

    assert script.main(args(cases_file)) == 2

    output = capsys.readouterr()
    assert "embedding provider failed" in output.err
    assert "private-provider-details" not in output.err

    environment.connection.assert_not_called()


def test_connection_failure_is_redacted(
    script, cases_file, environment, capsys
):
    environment.connection.side_effect = psycopg.OperationalError(
        "private-db-url"
    )

    assert script.main(args(cases_file)) == 2

    output = capsys.readouterr()
    assert "database operation failed" in output.err
    assert "private-db-url" not in output.err


def test_database_query_failure_closes_connection(
    script, cases_file, environment, capsys
):
    environment.evaluate.side_effect = psycopg.Error(
        "private-query-details"
    )

    assert script.main(args(cases_file)) == 2

    output = capsys.readouterr()
    assert "private-query-details" not in output.err
    assert not output.out

    environment.conn.close.assert_called_once()
