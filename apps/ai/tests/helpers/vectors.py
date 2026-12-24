"""Bulk-insert synthetic chunks + vectors for retrieval tests (fast: COPY, one transaction per call)."""
from __future__ import annotations

import uuid
from collections.abc import Sequence

from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.retrieval.vector import vector_literal


def seed_vectors(owner, ws, user, cfg, vectors: Sequence[Sequence[float]], *, filename: str = "synthetic.txt") -> list[uuid.UUID]:
    """One document with len(vectors) chunks, each with the given embedding. Returns the chunk ids in ordinal order."""
    ids = [uuid.uuid4() for _ in vectors]
    with tenant_tx(owner, ws):
        doc = owner.execute(
            """INSERT INTO documents (workspace_id, uploaded_by, filename, mime_type, size_bytes, content_sha256, storage_key, status)
               VALUES (%s, %s, %s, 'text/plain', 1, sha256(convert_to(gen_random_uuid()::text, 'UTF8')), 'synthetic', 'ready') RETURNING id""",
            (ws, user, filename),
        ).fetchone()["id"]
        # COPY is refused under row-level security, so use set-based INSERTs in batches
        for i in range(0, len(ids), 250):
            batch, vecs = ids[i : i + 250], vectors[i : i + 250]
            owner.execute(
                """INSERT INTO chunks (id, workspace_id, document_id, index_config_id, ordinal, content, content_sha256, token_count, char_start, char_end)
                   SELECT u.id, %s, %s, %s, u.ord, 'synthetic chunk ' || u.ord, '\\x00'::bytea, 1, 0, 1 FROM unnest(%s::uuid[], %s::int[]) AS u(id, ord)""",
                (ws, doc, cfg, batch, list(range(i, i + len(batch)))),
            )
            owner.execute(
                """INSERT INTO chunk_embeddings (chunk_id, workspace_id, index_config_id, embedding)
                   SELECT u.id, %s, %s, u.v::vector FROM unnest(%s::uuid[], %s::text[]) AS u(id, v)""",
                (ws, cfg, batch, [vector_literal(v) for v in vecs]),
            )
    return ids
