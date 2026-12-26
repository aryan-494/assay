import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from evalrag_ai.retrieval.cross_encoder import (
    DEFAULT_MODEL,
    CrossEncoderReranker,
)
from evalrag_ai.retrieval.rerank import RerankError


class FakeModel:
    def __init__(self):
        self.calls = []

    def predict(self, pairs, batch_size, show_progress_bar):
        self.calls.append((pairs, batch_size, show_progress_bar))
        return [float(len(passage)) for _, passage in pairs]


def test_model_loads_lazily_once_and_scores_query_passage_pairs():
    loads = []
    model = FakeModel()

    def loader(model_id, **options):
        loads.append((model_id, options))
        return model

    reranker = CrossEncoderReranker(
        local_files_only=True,
        batch_size=4,
        loader=loader,
    )

    assert loads == []

    assert reranker.score("q", ["a", "bbb"]) == [1.0, 3.0]
    assert reranker.score("q", ["cc"]) == [2.0]

    assert len(loads) == 1
    assert loads[0][0] == DEFAULT_MODEL

    assert model.calls[0] == (
        [("q", "a"), ("q", "bbb")],
        4,
        False,
    )


def test_empty_passages_do_not_load_model():
    def loader(*args, **kwargs):
        pytest.fail("Model must not be loaded")

    reranker = CrossEncoderReranker(loader=loader)

    assert reranker.score("question", []) == []


def test_cold_initialization_timing_and_warm_reuse():
    def loader(*args, **kwargs):
        time.sleep(0.02)
        return FakeModel()

    reranker = CrossEncoderReranker(loader=loader)

    assert reranker.prepare() >= 15.0
    assert reranker.prepare() == 0.0


@pytest.mark.parametrize("invalid", [
    [],
    [float("nan")],
    [float("inf")],
    [True],
    ["0.9"],
    [[0.5, 0.7]],
])
def test_invalid_model_outputs_raise(invalid):
    class BadModel:
        def predict(self, *args, **kwargs):
            return invalid

    reranker = CrossEncoderReranker(
        loader=lambda *args, **kwargs: BadModel()
    )

    with pytest.raises(RerankError):
        reranker.score("question", ["passage"])


def test_loader_errors_do_not_expose_raw_exception_details():
    def loader(*args, **kwargs):
        raise RuntimeError("private model path")

    reranker = CrossEncoderReranker(loader=loader)

    with pytest.raises(RerankError) as exc:
        reranker.prepare()

    assert "private model path" not in str(exc.value)
    assert exc.value.__suppress_context__


def test_scoring_errors_do_not_expose_raw_exception_details():
    class BrokenModel:
        def predict(self, *args, **kwargs):
            raise RuntimeError("private inference detail")

    reranker = CrossEncoderReranker(
        loader=lambda *args, **kwargs: BrokenModel()
    )

    with pytest.raises(RerankError) as exc:
        reranker.score("question", ["passage"])

    assert "private inference detail" not in str(exc.value)
    assert exc.value.__suppress_context__


def test_missing_dependency_reports_installation_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)

    with pytest.raises(RerankError, match="optional dependency"):
        CrossEncoderReranker().score("question", ["passage"])


def test_offline_loading_failure_is_explained(monkeypatch):
    class MissingModel:
        def __init__(self, *args, **kwargs):
            raise OSError("private cache path")

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(CrossEncoder=MissingModel),
    )

    with pytest.raises(RerankError, match="offline mode is on") as exc:
        CrossEncoderReranker(
            local_files_only=True
        ).prepare()

    assert "private cache path" not in str(exc.value)


def test_default_loader_passes_secure_options(monkeypatch):
    seen = {}

    class FakeCrossEncoder(FakeModel):
        def __init__(self, model_id, **kwargs):
            super().__init__()
            seen.update(model_id=model_id, **kwargs)

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(CrossEncoder=FakeCrossEncoder),
    )

    reranker = CrossEncoderReranker(
        local_files_only=True,
        max_length=128,
        revision="example-revision",
    )

    assert reranker.score("question", ["abc"]) == [3.0]

    assert seen == {
        "model_id": DEFAULT_MODEL,
        "max_length": 128,
        "device": "cpu",
        "local_files_only": True,
        "trust_remote_code": False,
        "revision": "example-revision",
    }


@pytest.mark.parametrize("kwargs", [
    {"batch_size": 0},
    {"batch_size": True},
    {"batch_size": 1.5},
    {"max_length": 7},
    {"max_length": 513},
    {"max_length": True},
    {"max_length": 32.5},
    {"local_files_only": "yes"},
    {"model_id": ""},
    {"device": ""},
    {"revision": ""},
])
def test_invalid_model_configuration_is_rejected(kwargs):
    with pytest.raises(RerankError):
        CrossEncoderReranker(**kwargs)


def test_importing_adapter_does_not_import_heavy_dependencies():
    code = """
import sys
import evalrag_ai.retrieval.cross_encoder

assert 'torch' not in sys.modules
assert 'transformers' not in sys.modules
assert 'sentence_transformers' not in sys.modules
"""

    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": "src"},
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_concurrent_initialization_loads_model_only_once():
    calls = []

    def loader(*args, **kwargs):
        calls.append(1)
        time.sleep(0.02)
        return FakeModel()

    reranker = CrossEncoderReranker(loader=loader)

    with ThreadPoolExecutor(max_workers=2) as executor:
        timings = list(executor.map(
            lambda _: reranker.prepare(),
            range(2),
        ))

    assert calls == [1]
    assert sum(ms > 0 for ms in timings) == 1
