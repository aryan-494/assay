"""Verify model evidence against the actual tenant-scoped database."""

from dataclasses import replace
from uuid import uuid4

import pytest
from psycopg import pq

from evalrag_ai.agent.errors import EvidenceIntegrityError
from evalrag_ai.agent.evidence import verify_evidence
from evalrag_ai.agent.retrievers import (
    HybridContextRetriever,
    RerankContextRetriever,
)
from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.retrieval.hybrid import HybridRetriever
from evalrag_ai.retrieval.rerank import RerankingRetriever

from helpers.hybrid_corpus import MODEL, PROVIDER, corpus
from helpers.rerankers import OverlapReranker
from helpers.semantic import ConceptEmbeddings


pytestmark = pytest.mark.integration


def retrieve(worker_conn, corpus, mode="hybrid"):
    adapter = HybridContextRetriever(
        HybridRetriever(
            worker_conn,
            ConceptEmbeddings(MODEL),
        ),
        mode=mode,
    )

    chunks = adapter.retrieve(
        corpus.ws,
        "payment gateway timed out",
        top_k=3,
        index_config_id=corpus.cfg,
    )

    assert chunks

    return chunks


@pytest.mark.parametrize("mode", [
    "vector", "fts", "hybrid",
])
def test_real_retrieval_evidence_is_verified(
    corpus, worker_conn, mode
):
    chunks = retrieve(worker_conn, corpus, mode)

    verified = verify_evidence(
        worker_conn,
        corpus.ws,
        corpus.cfg,
        chunks,
        top_k=3,
    )

    assert verified == chunks

    assert worker_conn.info.transaction_status == (
        pq.TransactionStatus.IDLE
    )


def test_reranked_evidence_is_verified(corpus, worker_conn):
    hybrid = HybridRetriever(
        worker_conn,
        ConceptEmbeddings(MODEL),
    )

    reranker = RerankingRetriever(
        hybrid,
        OverlapReranker(),
    )

    adapter = RerankContextRetriever(
        reranker,
        pool=20,
    )

    chunks = adapter.retrieve(
        corpus.ws,
        "payment gateway timed out",
        top_k=3,
        index_config_id=corpus.cfg,
    )

    assert chunks
    assert all(c.rerank_score is not None for c in chunks)

    assert verify_evidence(
        worker_conn,
        corpus.ws,
        corpus.cfg,
        chunks,
        top_k=3,
    ) == chunks


def test_forged_content_and_metadata_are_rejected(
    corpus, worker_conn
):
    original = retrieve(worker_conn, corpus)[0]

    changes = [
        {"content": "Forged confidential content"},
        {"document_id": uuid4()},
        {"filename": "forged-filename.txt"},
        {"ordinal": original.ordinal + 1},
        {"char_end": original.char_end + 1},
    ]

    for update in changes:
        forged = replace(original, **update)

        with pytest.raises(
            EvidenceIntegrityError,
            match="no longer matches",
        ):
            verify_evidence(
                worker_conn,
                corpus.ws,
                corpus.cfg,
                [forged],
                top_k=3,
            )

        assert worker_conn.info.transaction_status == (
            pq.TransactionStatus.IDLE
        )


def test_nonexistent_chunk_is_rejected(corpus, worker_conn):
    original = retrieve(worker_conn, corpus)[0]

    forged = replace(
        original,
        chunk_id=uuid4(),
    )

    with pytest.raises(EvidenceIntegrityError):
        verify_evidence(
            worker_conn,
            corpus.ws,
            corpus.cfg,
            [forged],
            top_k=3,
        )


def test_evidence_from_another_workspace_is_rejected(
    corpus, seed, worker_conn
):
    other = seed.tenant(
        provider=PROVIDER,
        model=MODEL,
    )

    chunks = retrieve(worker_conn, corpus)

    with pytest.raises(EvidenceIntegrityError):
        verify_evidence(
            worker_conn,
            other.ws,
            other.cfg,
            chunks,
            top_k=3,
        )


def test_wrong_recipe_in_same_workspace_is_rejected(
    corpus, worker_conn, owner
):
    import secrets

    chunks = retrieve(worker_conn, corpus)

    with tenant_tx(owner, corpus.ws):
        row = owner.execute(
            """
            INSERT INTO index_configs (
                workspace_id,
                name,
                chunk_strategy,
                chunk_size,
                chunk_overlap,
                embedding_provider,
                embedding_model,
                embedding_dim,
                config_hash,
                is_default
            )
            SELECT
                workspace_id,
                'day10-alternate',
                chunk_strategy,
                chunk_size,
                chunk_overlap,
                embedding_provider,
                embedding_model,
                embedding_dim,
                %s,
                false
            FROM index_configs
            WHERE id = %s
              AND workspace_id = %s
            RETURNING id
            """,
            (
                secrets.token_bytes(32),
                corpus.cfg,
                corpus.ws,
            ),
        ).fetchone()

    assert row is not None

    with pytest.raises(EvidenceIntegrityError):
        verify_evidence(
            worker_conn,
            corpus.ws,
            row["id"],
            chunks,
            top_k=3,
        )


def test_document_deleted_after_retrieval_is_rejected(
    corpus, worker_conn, owner
):
    chunks = retrieve(worker_conn, corpus)

    with tenant_tx(owner, corpus.ws):
        owner.execute(
            """
            UPDATE documents
            SET deleted_at = now()
            WHERE id = %s
              AND workspace_id = %s
            """,
            (chunks[0].document_id, corpus.ws),
        )

    with pytest.raises(EvidenceIntegrityError):
        verify_evidence(
            worker_conn,
            corpus.ws,
            corpus.cfg,
            chunks,
            top_k=3,
        )


def test_active_transaction_is_rejected(
    corpus, worker_conn
):
    chunks = retrieve(worker_conn, corpus)

    with tenant_tx(worker_conn, corpus.ws):
        with pytest.raises(
            EvidenceIntegrityError,
            match="idle database connection",
        ):
            verify_evidence(
                worker_conn,
                corpus.ws,
                corpus.cfg,
                chunks,
                top_k=3,
            )


def test_empty_evidence_requires_no_query(worker_conn):
    assert verify_evidence(
        worker_conn,
        uuid4(),
        uuid4(),
        [],
        top_k=3,
    ) == []
