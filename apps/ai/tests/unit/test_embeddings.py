import math

import httpx
import pytest

from evalrag_ai.core.config import SettingsError, load_settings
from evalrag_ai.ingestion.errors import EmbeddingError
from evalrag_ai.providers.embeddings import FakeEmbeddings, GeminiEmbeddings, build_embedding_provider

KEY = "fake-test-key-not-real"


def vec(n=768, v=0.5):
    return [v] * n


def gemini(handler, **kw):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return GeminiEmbeddings("gemini-embedding-001", KEY, client=client, sleep=lambda s: None, **kw)


def ok(request: httpx.Request, dim=768):
    n = len(request.read() and __import__("json").loads(request.content)["requests"])
    return httpx.Response(200, json={"embeddings": [{"values": vec(dim)} for _ in range(n)]})


def test_fake_is_deterministic_unit_length_and_768():
    f = FakeEmbeddings("m")
    a, b = f.embed_documents(["hello", "hello"]), f.embed_documents(["other"])
    assert a[0] == a[1] != b[0] and len(a[0]) == 768
    assert math.isclose(sum(x * x for x in a[0]), 1.0, rel_tol=1e-9)
    assert f.model_key == "fake:m:768"


def test_gemini_request_shape_and_normalization():
    seen = {}

    def handler(request):
        seen["url"], seen["key"] = str(request.url), request.headers.get("x-goog-api-key")
        seen["body"] = __import__("json").loads(request.content)
        return ok(request)

    out = gemini(handler).embed_documents(["a", "b"])
    assert seen["url"].endswith("/models/gemini-embedding-001:batchEmbedContents") and KEY not in seen["url"]
    assert seen["key"] == KEY
    r = seen["body"]["requests"][0]
    assert (r["model"], r["taskType"], r["outputDimensionality"]) == ("models/gemini-embedding-001", "RETRIEVAL_DOCUMENT", 768)
    assert math.isclose(sum(x * x for x in out[0]), 1.0, rel_tol=1e-9)  # truncated vectors are re-normalized


def test_gemini_batches():
    sizes = []

    def handler(request):
        sizes.append(len(__import__("json").loads(request.content)["requests"]))
        return ok(request)

    assert len(gemini(handler, batch_size=3).embed_documents([str(i) for i in range(7)])) == 7
    assert sizes == [3, 3, 1]


def test_gemini_retries_transient_then_succeeds():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(503, json={}) if calls["n"] < 3 else ok(request)

    gemini(handler).embed_documents(["a"])
    assert calls["n"] == 3


def test_gemini_gives_up_and_never_leaks_key():
    def handler(request):
        return httpx.Response(429, json={"error": {"message": f"quota exceeded for key {KEY}"}})

    with pytest.raises(EmbeddingError) as e:
        gemini(handler).embed_documents(["a"])
    assert "4 attempts" in str(e.value) and KEY not in str(e.value)


def test_gemini_permanent_error_is_not_retried():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(400, json={"error": {"message": f"API key not valid {KEY}"}})

    with pytest.raises(EmbeddingError) as e:
        gemini(handler).embed_documents(["a"])
    assert calls["n"] == 1 and KEY not in str(e.value) and "HTTP 400" in str(e.value)


def test_gemini_timeout_and_bad_shapes():
    def boom(request):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(EmbeddingError, match="timed out"):
        gemini(boom).embed_documents(["a"])
    with pytest.raises(EmbeddingError, match="unexpected format"):
        gemini(lambda r: httpx.Response(200, json={"nope": 1})).embed_documents(["a"])
    with pytest.raises(EmbeddingError, match="768"):
        gemini(lambda r: ok(r, dim=512)).embed_documents(["a"])
    with pytest.raises(EmbeddingError, match="1 embeddings for 2"):
        gemini(lambda r: httpx.Response(200, json={"embeddings": [{"values": vec()}]})).embed_documents(["a", "b"])


def settings(**kw):
    base = dict(_env_file=None, database_url_worker="postgresql://u:p@h/d", s3_bucket="bkt", s3_access_key="a", s3_secret_key="b",
                embedding_provider="fake", embedding_model="m")
    return load_settings(**{**base, **kw})


def test_factory():
    assert build_embedding_provider(settings()).name == "fake"
    with pytest.raises(SettingsError, match="not supported"):
        build_embedding_provider(settings(embedding_provider="openai"))
    with pytest.raises(SettingsError, match="GEMINI_API_KEY"):
        build_embedding_provider(settings(embedding_provider="gemini"))
