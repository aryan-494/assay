"""Question -> embedding -> vector search, with the safety checks that keep results meaningful."""
from __future__ import annotations

from uuid import UUID

import psycopg

from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.providers.embeddings import EmbeddingProvider, make_model_key
from evalrag_ai.retrieval.errors import EmbeddingModelMismatch, IndexConfigNotFound, InvalidQuery
from evalrag_ai.retrieval.types import SearchResult
from evalrag_ai.retrieval.vector import Strategy, vector_search

MAX_QUESTION_CHARS = 8_000


class VectorRetriever:
    def __init__(
        self, conn: psycopg.Connection, embedder: EmbeddingProvider, *,
        exact_threshold: int = 10_000, ef_search: int = 200, ef_max: int = 1000, overfetch: int = 3, timeout_ms: int = 5_000,
    ) -> None:
        self._conn, self._embedder = conn, embedder
        self._opts = dict(exact_threshold=exact_threshold, ef_search=ef_search, ef_max=ef_max, overfetch=overfetch, timeout_ms=timeout_ms)

    def default_index_config(self, workspace_id: UUID) -> UUID:
        with tenant_tx(self._conn, workspace_id):
            row = self._conn.execute("SELECT id FROM index_configs WHERE workspace_id = %s AND is_default", (workspace_id,)).fetchone()
        if row is None:
            raise IndexConfigNotFound("This workspace has no default index recipe.")
        return row["id"]

    def _check_recipe(self, workspace_id: UUID, index_config_id: UUID) -> None:
        with tenant_tx(self._conn, workspace_id):
            row = self._conn.execute(
                "SELECT embedding_provider, embedding_model, embedding_dim FROM index_configs WHERE id = %s AND workspace_id = %s",
                (index_config_id, workspace_id),
            ).fetchone()
        if row is None:
            raise IndexConfigNotFound("That index recipe does not exist in this workspace.")
        stored = make_model_key(row["embedding_provider"], row["embedding_model"], row["embedding_dim"])
        if stored != self._embedder.model_key:
            raise EmbeddingModelMismatch(
                f"This index was built with {stored} but the configured embedder is {self._embedder.model_key}. "
                "Vectors from different models cannot be compared; set EMBEDDING_PROVIDER / EMBEDDING_MODEL to match the recipe."
            )

    def retrieve(
        self, workspace_id: UUID, question: str, *, index_config_id: UUID | None = None, top_k: int = 5, strategy: Strategy = "auto"
    ) -> SearchResult:
        question = (question or "").strip()
        if not question:
            raise InvalidQuery("The question is empty.")
        if len(question) > MAX_QUESTION_CHARS:
            raise InvalidQuery(f"The question is longer than {MAX_QUESTION_CHARS} characters.")
        cfg = index_config_id or self.default_index_config(workspace_id)
        self._check_recipe(workspace_id, cfg)
        vector = self._embedder.embed_query(question)  # a network call for real providers: no database transaction is open here
        return vector_search(self._conn, workspace_id=workspace_id, index_config_id=cfg, query_vector=vector, top_k=top_k, strategy=strategy, **self._opts)
