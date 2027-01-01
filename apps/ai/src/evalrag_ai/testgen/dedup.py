"""Question de-duplication: normalized exact match, then semantic similarity with the existing embedding provider.

The semantic threshold is configuration, not a constant of nature: cosine similarity values depend on the embedding
model, so the default (see params.DedupParams) is an UNCALIBRATED starting point. Every accepted case records its
nearest neighbour's similarity, which is the data needed to calibrate it (`testgen dedup-report`).
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from uuid import UUID

import psycopg

from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.providers.embeddings import EmbeddingProvider
from evalrag_ai.testgen.checks import question_key


def _vec(v: list[float]) -> str:
    return "[" + ",".join(format(x, ".9g") for x in v) + "]"


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    if not math.isfinite(n) or n == 0:
        raise ValueError("unusable embedding")
    return [x / n for x in v]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass(frozen=True, slots=True)
class DuplicateVerdict:
    duplicate: bool
    reason: str | None          # 'duplicate_exact' | 'duplicate_semantic' | None
    nearest_similarity: float | None
    nearest_key: str | None


class QuestionIndex:
    """In-memory index of the questions already accepted in this dataset (bounded by the dataset target)."""

    def __init__(self, embedder: EmbeddingProvider, threshold: float | None) -> None:
        self._embedder, self._threshold = embedder, threshold
        self._keys: set[str] = set()
        self._vectors: list[tuple[str, list[float]]] = []
        self.embedding_calls = 0

    def __len__(self) -> int:
        return len(self._keys)

    def embed(self, conn: psycopg.Connection, workspace_id: UUID, question: str) -> list[float] | None:
        """Unit vector for a question, cached per workspace and model in embedding_cache. None when semantic dedup is off."""
        if self._threshold is None:
            return None
        key = hashlib.sha256(question_key(question).encode("utf-8")).digest()
        with tenant_tx(conn, workspace_id):
            row = conn.execute(
                "SELECT embedding::text AS e FROM embedding_cache WHERE workspace_id = %s AND model_key = %s AND content_sha256 = %s",
                (workspace_id, self._embedder.model_key, key),
            ).fetchone()
        if row is not None:
            return _unit([float(x) for x in row["e"].strip("[]").split(",")])
        vec = self._embedder.embed_documents([question])[0]  # network call: no transaction is open
        self.embedding_calls += 1
        unit = _unit(vec)
        with tenant_tx(conn, workspace_id):
            conn.execute(
                "INSERT INTO embedding_cache (workspace_id, model_key, content_sha256, embedding) VALUES (%s, %s, %s, %s::vector) ON CONFLICT DO NOTHING",
                (workspace_id, self._embedder.model_key, key, _vec(unit)),
            )
        return unit

    def check(self, question: str, vector: list[float] | None) -> DuplicateVerdict:
        key = question_key(question)
        if key in self._keys:
            return DuplicateVerdict(True, "duplicate_exact", 1.0, key)
        best, best_key = None, None
        if vector is not None:
            for k, v in self._vectors:
                s = cosine(vector, v)
                if best is None or s > best:
                    best, best_key = s, k
        if best is not None and self._threshold is not None and best >= self._threshold:
            return DuplicateVerdict(True, "duplicate_semantic", round(best, 4), best_key)
        return DuplicateVerdict(False, None, None if best is None else round(best, 4), best_key)

    def add(self, question: str, vector: list[float] | None) -> None:
        key = question_key(question)
        self._keys.add(key)
        if vector is not None:
            self._vectors.append((key, vector))
