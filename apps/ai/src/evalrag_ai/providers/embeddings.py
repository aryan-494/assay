"""Embedding providers. Selected by EMBEDDING_PROVIDER / EMBEDDING_MODEL; keys come from the environment only."""
from __future__ import annotations

import hashlib
import math
import random
import re
import struct
import time
from collections.abc import Callable
from typing import Protocol

import httpx

from evalrag_ai.core.config import EMBEDDING_DIM, SettingsError, WorkerSettings
from evalrag_ai.ingestion.errors import EmbeddingError


class EmbeddingProvider(Protocol):
    name: str
    model: str
    dimensions: int

    @property
    def model_key(self) -> str: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def make_model_key(provider: str, model: str, dim: int) -> str:
    """Cache key part: vectors from different providers, models or sizes must never mix."""
    return f"{provider}:{model}:{dim}"


def _l2(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0 else vec


def _check(vectors: list[list[float]], expected_count: int, dim: int) -> list[list[float]]:
    if len(vectors) != expected_count:
        raise EmbeddingError(f"The provider returned {len(vectors)} embeddings for {expected_count} inputs.")
    for v in vectors:
        if len(v) != dim:
            raise EmbeddingError(f"The provider returned a {len(v)}-dimension embedding; the index recipe needs {dim}.")
        if not all(math.isfinite(x) for x in v):
            raise EmbeddingError("The provider returned a non-finite embedding value.")
    return vectors


class FakeEmbeddings:
    """Deterministic hash-based vectors for local development and tests. NOT semantic: similar texts are not close."""

    name = "fake"

    def __init__(self, model: str, dimensions: int = EMBEDDING_DIM) -> None:
        self.model, self.dimensions = model, dimensions

    @property
    def model_key(self) -> str:
        return make_model_key(self.name, self.model, self.dimensions)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            raw = hashlib.shake_256(t.encode("utf-8")).digest(4 * self.dimensions)
            vec = [x / 2**31 for x in struct.unpack(f"<{self.dimensions}i", raw)]
            out.append(_l2(vec))
        return _check(out, len(texts), self.dimensions)

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset("a an and are as at be by for from has have how in is it of on or that the this to was what when where which who why with".split())


def _stem(tok: str) -> str:
    """Tiny suffix stripper so 'vaccines' and 'vaccine' (or 'scheduled' and 'schedule') share a bucket. Not a real stemmer."""
    for suffix in ("ing", "ed", "s"):
        if len(tok) > len(suffix) + 3 and tok.endswith(suffix) and not tok.endswith("ss"):
            return tok[: -len(suffix)]
    return tok


class HashingEmbeddings:
    """Dev/test provider: a bag of hashed words. Texts that share words are close, so toy retrieval demos give sensible answers
    without any API key. It is lexical, not semantic (no synonyms), and must never be used for real quality numbers."""

    name = "hashing"

    def __init__(self, model: str, dimensions: int = EMBEDDING_DIM) -> None:
        self.model, self.dimensions = model, dimensions
        self._fallback = FakeEmbeddings(model, dimensions)

    @property
    def model_key(self) -> str:
        return make_model_key(self.name, self.model, self.dimensions)

    def _vector(self, text: str) -> list[float]:
        counts: dict[str, int] = {}
        for tok in map(_stem, _TOKEN.findall(text.lower())):
            if tok not in _STOPWORDS:
                counts[tok] = counts.get(tok, 0) + 1
        vec = [0.0] * self.dimensions
        for tok, n in counts.items():
            h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "little")
            vec[h % self.dimensions] += (1.0 + math.log(n)) * (1.0 if (h >> 63) & 1 else -1.0)
        if not any(vec):  # no usable words (for example only punctuation): fall back so the vector is never all zeros
            return self._fallback.embed_documents([text])[0]
        return _l2(vec)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return _check([self._vector(t) for t in texts], len(texts), self.dimensions)

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class GeminiEmbeddings:
    """Gemini Developer API `models/{model}:batchEmbedContents` over HTTPS.

    The key is sent in a header (never in the URL) and scrubbed from any error text. Transient failures (HTTP 429/5xx,
    timeouts) are retried a few times inside one call; that is independent of any job-level retry.
    """

    name = "gemini"
    BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
    _TRANSIENT = {429, 500, 502, 503, 504}

    def __init__(
        self,
        model: str,
        api_key: str,
        *,
        dimensions: int = EMBEDDING_DIM,
        batch_size: int = 50,
        client: httpx.Client | None = None,
        max_attempts: int = 4,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model, self.dimensions = model, dimensions
        self._key, self._batch, self._max_attempts, self._sleep = api_key, batch_size, max_attempts, sleep
        self._client = client or httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0))

    @property
    def model_key(self) -> str:
        return make_model_key(self.name, self.model, self.dimensions)

    def _scrub(self, text: str) -> str:
        return text.replace(self._key, "***")[:200]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self._batch):
            vectors.extend(self._embed_batch(texts[i : i + self._batch]))
        return _check(vectors, len(texts), self.dimensions)

    def embed_query(self, text: str) -> list[float]:
        """Questions use Gemini's RETRIEVAL_QUERY task type; stored chunks use RETRIEVAL_DOCUMENT. Same model, same vector space."""
        return _check(self._embed_batch([text], task_type="RETRIEVAL_QUERY"), 1, self.dimensions)[0]

    def _embed_batch(self, batch: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        body = {
            "requests": [
                {
                    "model": f"models/{self.model}",
                    "content": {"parts": [{"text": t}]},
                    "taskType": task_type,
                    "outputDimensionality": self.dimensions,
                }
                for t in batch
            ]
        }
        url = f"{self.BASE_URL}/models/{self.model}:batchEmbedContents"
        last = "no attempt made"
        for attempt in range(1, self._max_attempts + 1):
            try:
                resp = self._client.post(url, json=body, headers={"x-goog-api-key": self._key})
            except httpx.TimeoutException:
                last = "request timed out"
            except httpx.HTTPError as exc:
                last = f"network error ({type(exc).__name__})"
            else:
                if resp.status_code == 200:
                    return self._parse(resp, len(batch))
                last = f"HTTP {resp.status_code}: {self._error_message(resp)}"
                if resp.status_code not in self._TRANSIENT:
                    raise EmbeddingError(f"Gemini embeddings request failed ({last}).", retryable=False)
            if attempt < self._max_attempts:
                self._sleep(min(30.0, 1.0 * 2 ** (attempt - 1)) * (0.5 + random.random()))
        # Transient trouble that outlasted the in-call retries: a later job-level retry may well succeed.
        raise EmbeddingError(f"Gemini embeddings request failed after {self._max_attempts} attempts ({last}).", retryable=True)

    def _error_message(self, resp: httpx.Response) -> str:
        try:
            msg = resp.json()["error"]["message"]
        except Exception:
            msg = "no error details"
        return self._scrub(str(msg))

    def _parse(self, resp: httpx.Response, expected: int) -> list[list[float]]:
        try:
            items = resp.json()["embeddings"]
            vectors = [[float(x) for x in item["values"]] for item in items]
        except Exception:
            raise EmbeddingError("Gemini returned a response in an unexpected format.", retryable=True) from None
        # Truncated (reduced-size) Gemini embeddings are not unit length; normalize so cosine distance behaves.
        return _check([_l2(v) for v in vectors], expected, self.dimensions)


def build_embedding_provider(settings: WorkerSettings) -> EmbeddingProvider:
    provider = settings.embedding_provider.strip().lower()
    model = settings.embedding_model.strip()
    if provider == "fake":
        return FakeEmbeddings(model)
    if provider == "hashing":
        return HashingEmbeddings(model)
    if provider == "gemini":
        if settings.gemini_api_key is None:
            raise SettingsError("EMBEDDING_PROVIDER=gemini needs GEMINI_API_KEY (or GOOGLE_API_KEY) in the environment.")
        return GeminiEmbeddings(model, settings.gemini_api_key.get_secret_value(), batch_size=settings.embed_batch_size)
    raise SettingsError(f"EMBEDDING_PROVIDER={provider!r} is not supported (supported: gemini, fake, hashing).")
