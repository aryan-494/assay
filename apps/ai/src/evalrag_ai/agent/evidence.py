"""Revalidate retrieval evidence before transmitting it to the model."""

from __future__ import annotations

from uuid import UUID

import psycopg
from psycopg import pq

from evalrag_ai.agent.errors import EvidenceIntegrityError
from evalrag_ai.agent.retrievers import validate_context_chunks
from evalrag_ai.agent.types import ContextChunk
from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.retrieval.errors import InvalidQuery


_SQL = """
SELECT
    c.id AS chunk_id,
    c.document_id,
    d.filename,
    c.ordinal,
    c.content,
    c.char_start,
    c.char_end,
    c.page_start,
    c.page_end
FROM chunks c
JOIN documents d
    ON d.id = c.document_id
   AND d.workspace_id = c.workspace_id
WHERE c.workspace_id = %s
  AND c.index_config_id = %s
  AND d.deleted_at IS NULL
  AND c.id = ANY(%s::uuid[])
"""


def verify_evidence(
    conn: psycopg.Connection,
    workspace_id: UUID,
    index_config_id: UUID,
    chunks: list[ContextChunk],
    *,
    top_k: int,
) -> list[ContextChunk]:
    """Fail closed if any retrieved passage cannot be verified."""

    if (
        not isinstance(workspace_id, UUID)
        or not isinstance(index_config_id, UUID)
    ):
        raise InvalidQuery(
            "Invalid workspace or index recipe."
        )

    chunks = validate_context_chunks(chunks, top_k)

    if conn.info.transaction_status != pq.TransactionStatus.IDLE:
        raise EvidenceIntegrityError(
            "Evidence validation requires an idle database connection."
        )

    if not chunks:
        return []

    ids = [chunk.chunk_id for chunk in chunks]

    try:
        with tenant_tx(conn, workspace_id):
            rows = conn.execute(
                _SQL,
                (workspace_id, index_config_id, ids),
            ).fetchall()

    except psycopg.Error:
        raise EvidenceIntegrityError(
            "Retrieved evidence could not be validated."
        ) from None

    by_id = {
        row["chunk_id"]: row
        for row in rows
    }

    if len(by_id) != len(chunks):
        raise EvidenceIntegrityError(
            "Retrieved evidence is missing or no longer available."
        )

    for chunk in chunks:
        row = by_id.get(chunk.chunk_id)

        if row is None:
            raise EvidenceIntegrityError(
                "Retrieved evidence is missing or no longer available."
            )

        # Reject forged metadata or content, including stale results
        # whose source changed after the original retrieval.
        if any(
            row[field] != getattr(chunk, field)
            for field in (
                "document_id",
                "filename",
                "ordinal",
                "content",
                "char_start",
                "char_end",
                "page_start",
                "page_end",
            )
        ):
            raise EvidenceIntegrityError(
                "Retrieved evidence no longer matches its source."
            )

    return chunks
