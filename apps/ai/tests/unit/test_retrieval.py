import json
import math
import random

import httpx
import pytest

from evalrag_ai.providers.embeddings import FakeEmbeddings, GeminiEmbeddings, HashingEmbeddings, build_embedding_provider
from evalrag_ai.core.config import load_settings
from evalrag_ai.retrieval import InvalidQuery, VectorHit
from evalrag_ai.retrieval.recall import clustered_vectors, make_centers
from evalrag_ai.retrieval.vector import _version_tuple, supports_iterative_scan, validate_query_vector, vector_literal


def cos(a, b):
    return sum(x * y for x, y in zip(a, b))


def test_hashing_embeddings_are_unit_length_deterministic_and_word_overlap_means_closeness():
    h = HashingEmbeddings("m")
    a, b, c = h.embed_documents(["the cat sat on the mat", "a cat on a mat", "quarterly revenue forecast"])
    assert len(a) == 768 and math.isclose(math.sqrt(cos(a, a)), 1.0, rel_tol=1e-9)
    assert h.embed_query("the cat sat on the mat") == a
    assert cos(a, b) > 0.5 > cos(a, c)
    assert h.model_key == "hashing:m:768"


def test_hashing_never_returns_a_zero_vector():
    for text in ["", "!!!", "the a an"]:
        v = HashingEmbeddings("m").embed_query(text)
        assert any(v) and math.isclose(cos(v, v), 1.0, rel_tol=1e-9)


def test_embed_query_exists_on_every_provider_and_matches_documents_for_local_ones():
    assert FakeEmbeddings("m").embed_query("x") == FakeEmbeddings("m").embed_documents(["x"])[0]


def test_gemini_queries_use_the_query_task_type_and_documents_do_not():
    seen = []

    def handler(request: httpx.Request):
        body = json.loads(request.content)
        seen.append({r["taskType"] for r in body["requests"]})
        return httpx.Response(200, json={"embeddings": [{"values": [0.5] * 768} for _ in body["requests"]]})

    g = GeminiEmbeddings("gemini-embedding-001", "fake-test-key-not-real", client=httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda s: None)
    v = g.embed_query("what is rls?")
    g.embed_documents(["a chunk"])
    assert seen == [{"RETRIEVAL_QUERY"}, {"RETRIEVAL_DOCUMENT"}]
    assert len(v) == 768 and math.isclose(cos(v, v), 1.0, rel_tol=1e-9)


def test_factory_knows_the_hashing_provider():
    s = load_settings(_env_file=None, database_url_worker="postgresql://x", s3_bucket="b", s3_access_key="k", s3_secret_key="s",
                      embedding_provider="hashing", embedding_model="hash-768")
    assert isinstance(build_embedding_provider(s), HashingEmbeddings)


@pytest.mark.parametrize("v,expected", [("0.6.0", (0, 6, 0)), ("0.8.1", (0, 8, 1)), ("0.7.4-rc1", (0, 7, 4)), ("1.0", (1, 0))])
def test_version_parsing(v, expected):
    assert _version_tuple(v) == expected


def test_iterative_scan_only_from_0_8():
    assert not supports_iterative_scan("0.6.0") and not supports_iterative_scan("0.7.9") and supports_iterative_scan("0.8.0") and supports_iterative_scan("1.0.0")


@pytest.mark.parametrize("bad", [[], [1.0] * 10, [0.0] * 768, [float("nan")] * 768, [float("inf")] * 768])
def test_vector_validation_rejects(bad):
    with pytest.raises(InvalidQuery):
        validate_query_vector(bad)


def test_vector_validation_accepts_a_good_vector_and_literal_round_trips():
    v = HashingEmbeddings("m").embed_query("hello world")
    validate_query_vector(v)
    lit = vector_literal(v)
    assert lit.startswith("[") and lit.endswith("]") and [float(x) for x in lit[1:-1].split(",")] == v


def test_hit_score_is_similarity():
    h = VectorHit(1, None, None, "f", 0, "c", 0, 1, None, None, 0.25)  # type: ignore[arg-type]
    assert h.score == 0.75


def test_synthetic_clusters_are_unit_length_and_reproducible():
    c = make_centers(random.Random(1), 5, 768)
    a = clustered_vectors(random.Random(2), c, 3)
    assert a == clustered_vectors(random.Random(2), c, 3)
    assert all(math.isclose(cos(v, v), 1.0, rel_tol=1e-9) for v in a)


def test_light_stemming_joins_simple_plurals_and_endings():
    h = HashingEmbeddings("m")
    assert h.embed_query("vaccines") == h.embed_query("vaccine")
    assert cos(h.embed_query("testing"), h.embed_query("test")) > 0.99
