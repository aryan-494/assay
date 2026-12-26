"""Database-backed reranking tests with simulated scorers."""

import secrets

import pytest
from psycopg.pq import TransactionStatus

from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.ingestion.errors import EmbeddingError
from evalrag_ai.retrieval import InvalidQuery
from evalrag_ai.retrieval.hybrid import HybridRetriever
from evalrag_ai.retrieval.rerank import RerankError, RerankingRetriever
from evalrag_ai.worker.handlers.ingest_document import Deps
from evalrag_ai.worker.main import run_worker
from helpers.rerankers import (
    BrokenReranker,
    ConstantReranker,
    OracleReranker,
    OverlapReranker,
)
from helpers.semantic import ConceptEmbeddings
from helpers.hybrid_corpus import CORPUS, MODEL, PROVIDER, corpus

pytestmark = pytest.mark.integration


@pytest.fixture()
def hybrid(worker_conn):
    return HybridRetriever(worker_conn, ConceptEmbeddings(MODEL))


def test_rerank_off_equals_plain_hybrid(corpus, hybrid):
    plain = hybrid.retrieve(corpus.ws, "error means", top_k=6)
    res = RerankingRetriever(hybrid, ConstantReranker()).retrieve(corpus.ws, "error means", top_k=6, rerank=False)
    assert [h.chunk.chunk_id for h in res.hits] == [h.chunk_id for h in plain.hits] and [h.score for h in plain.hits] == [h.chunk.score for h in res.hits]


def test_constant_scores_reproduce_the_hybrid_order_exactly(corpus, hybrid):
    plain = hybrid.retrieve(corpus.ws, "error means", top_k=6)
    res = RerankingRetriever(hybrid, ConstantReranker()).retrieve(corpus.ws, "error means", top_k=6, rerank=True)
    assert [h.chunk.chunk_id for h in res.hits] == [h.chunk_id for h in plain.hits] and res.stats.moved == 0


def test_a_result_below_top_k_can_be_promoted_because_the_whole_pool_is_scored(corpus, hybrid):
    base = hybrid.retrieve(corpus.ws, "error means", top_k=12)  # 'error' matches many documents; hybrid order is what it is
    buried = base.hits[8]  # hybrid position 9: far outside any top_k=3
    marker = buried.content[:20]
    assert all(marker not in h.content for h in base.hits[:8])
    rer = OracleReranker(marker)
    res = RerankingRetriever(hybrid, rer, pool=20).retrieve(corpus.ws, "error means", top_k=3, rerank=True)
    assert res.hits[0].chunk.chunk_id == buried.chunk_id and res.hits[0].hybrid_rank == 9 and res.hits[0].rank_delta == 8
    assert len(res.hits) == 3 and len(rer.seen[0]) == res.stats.pool_received > 3  # the reranker saw more than top_k passages
    # with top_k == pool == 3 the buried result would never have been seen: this is the truncation problem the pool design avoids
    narrow = RerankingRetriever(hybrid, OracleReranker(marker), pool=3).retrieve(corpus.ws, "error means", top_k=3, rerank=True)
    assert buried.chunk_id not in [h.chunk.chunk_id for h in narrow.hits]


def test_every_mode_can_be_reranked_and_fts_needs_no_embedder(corpus, worker_conn, hybrid):
    for mode in ("vector", "fts", "hybrid"):
        res = RerankingRetriever(hybrid, OverlapReranker()).retrieve(corpus.ws, "payment gateway timed out", mode=mode, top_k=3, rerank=True)
        assert res.hits and res.stats.mode == mode and res.stats.reranked
    res = RerankingRetriever(HybridRetriever(worker_conn, None), OverlapReranker()).retrieve(corpus.ws, "payment gateway timed out", mode="fts", top_k=3, rerank=True)
    assert res.hits[0].filename == "payment-error.txt"


def test_results_are_sorted_by_score_and_latency_is_recorded(corpus, hybrid):
    res = RerankingRetriever(hybrid, OverlapReranker()).retrieve(corpus.ws, "Why did the payment gateway time out with E-4417?", top_k=5, rerank=True)
    scores = [h.rerank_score for h in res.hits]
    assert scores == sorted(scores, reverse=True) and res.hits[0].filename == "payment-error.txt"
    s = res.stats
    assert s.rerank_ms >= 0 and s.retrieval_ms > 0 and s.total_ms >= s.retrieval_ms and s.model == "simulated-overlap" and s.scored == s.pool_received


def test_reranker_only_sees_passages_of_the_callers_workspace(corpus, seed, settings, s3, hybrid):
    other = seed.tenant(provider=PROVIDER, model=MODEL)
    seed.document(other, b"Top secret rival launch plan refund payment error", filename="rival.txt")
    st = settings.model_copy(update={"embedding_provider": PROVIDER, "embedding_model": MODEL})
    run_worker(st, Deps(st, s3, ConceptEmbeddings(MODEL)), once=True, worker_id="w-rr", workspace_ids=[other.ws])
    rer = OverlapReranker()
    res = RerankingRetriever(hybrid, rer).retrieve(corpus.ws, "refund payment error", top_k=5, rerank=True)
    assert all("rival" not in p.lower() for batch in rer.seen for p in batch) and all(h.filename != "rival.txt" for h in res.hits)
    assert other.ws != corpus.ws and RerankingRetriever(hybrid, OverlapReranker()).retrieve(other.ws, "refund payment error", rerank=True).hits[0].filename == "rival.txt"


def test_reranker_failure_raises_and_does_not_return_unreranked_results(corpus, hybrid):
    with pytest.raises(RerankError):
        RerankingRetriever(hybrid, BrokenReranker(exc=RuntimeError("boom"))).retrieve(corpus.ws, "refund", rerank=True)
    with pytest.raises(RerankError):
        RerankingRetriever(hybrid, BrokenReranker(result=lambda n: [float("nan")] * n)).retrieve(corpus.ws, "refund", rerank=True)


def test_day8_errors_still_propagate(corpus, hybrid):
    rr = RerankingRetriever(hybrid, ConstantReranker())
    with pytest.raises(InvalidQuery):
        rr.retrieve(corpus.ws, "   ", rerank=True)
    from uuid import uuid4
    from evalrag_ai.retrieval import IndexConfigNotFound
    with pytest.raises(IndexConfigNotFound):
        rr.retrieve(corpus.ws, "refund", index_config_id=uuid4(), rerank=True)




def test_reranker_only_receives_passages_from_selected_recipe(
    corpus, seed, settings, s3, owner, hybrid
):
    with tenant_tx(owner, corpus.ws):
        alternate_cfg = owner.execute(
            """
            INSERT INTO index_configs (
                workspace_id, name, chunk_strategy,
                chunk_size, chunk_overlap,
                embedding_provider, embedding_model,
                embedding_dim, config_hash, is_default
            )
            VALUES (
                %s, 'rerank alternate', 'recursive',
                256, 40, %s, %s, 768, %s, false
            )
            RETURNING id
            """,
            (
                corpus.ws,
                PROVIDER,
                MODEL,
                secrets.token_bytes(32),
            ),
        ).fetchone()["id"]

    alternate = type(corpus)(
        corpus.ws,
        corpus.user,
        alternate_cfg,
    )

    marker = "alternate recipe marker"

    alternate_doc, _ = seed.document(
        alternate,
        f"{marker} refund policy for purchases".encode(),
        filename="alternate-refund.txt",
    )

    st = settings.model_copy(update={
        "embedding_provider": PROVIDER,
        "embedding_model": MODEL,
    })

    assert run_worker(
        st,
        Deps(st, s3, ConceptEmbeddings(MODEL)),
        once=True,
        worker_id="w-rerank-alternate",
        workspace_ids=[corpus.ws],
    ) == 1

    for mode in ("vector", "fts", "hybrid"):
        default_scorer = OverlapReranker()

        default_result = RerankingRetriever(
            hybrid,
            default_scorer,
        ).retrieve(
            corpus.ws,
            "refund policy",
            mode=mode,
            rerank=True,
        )

        assert default_scorer.seen

        assert all(
            marker not in passage
            for batch in default_scorer.seen
            for passage in batch
        )

        assert all(
            hit.document_id != alternate_doc
            for hit in default_result.hits
        )

        alternate_scorer = OverlapReranker()

        alternate_result = RerankingRetriever(
            hybrid,
            alternate_scorer,
        ).retrieve(
            corpus.ws,
            "refund policy",
            mode=mode,
            index_config_id=alternate_cfg,
            rerank=True,
        )

        assert alternate_scorer.seen

        assert all(
            marker in passage
            for batch in alternate_scorer.seen
            for passage in batch
        )

        assert {
            hit.document_id
            for hit in alternate_result.hits
        } == {alternate_doc}


def test_model_execution_happens_outside_database_transaction(
    corpus, hybrid, worker_conn
):
    class TransactionCheckingReranker(ConstantReranker):
        def prepare(self):
            assert (
                worker_conn.info.transaction_status
                == TransactionStatus.IDLE
            )
            return 0.0

        def score(self, query, passages):
            assert (
                worker_conn.info.transaction_status
                == TransactionStatus.IDLE
            )
            return super().score(query, passages)

    result = RerankingRetriever(
        hybrid,
        TransactionCheckingReranker(),
    ).retrieve(
        corpus.ws,
        "refund",
        rerank=True,
    )

    assert result.hits
    assert result.stats.scored > 0


def test_deleted_documents_never_reach_reranker(
    corpus, hybrid, owner
):
    with tenant_tx(owner, corpus.ws):
        owner.execute(
            """
            UPDATE documents
            SET deleted_at = now()
            WHERE workspace_id = %s AND filename = %s
            """,
            (corpus.ws, "refunds.txt"),
        )

    for mode in ("vector", "fts", "hybrid"):
        scorer = OverlapReranker()

        result = RerankingRetriever(
            hybrid,
            scorer,
        ).retrieve(
            corpus.ws,
            "refund purchase",
            mode=mode,
            rerank=True,
        )

        assert all(
            hit.filename != "refunds.txt"
            for hit in result.hits
        )

        assert all(
            "thirty days for a full refund" not in passage
            for batch in scorer.seen
            for passage in batch
        )


def test_embedding_failure_prevents_reranker_execution(
    corpus, worker_conn
):
    class FailingEmbeddings(ConceptEmbeddings):
        def embed_query(self, text):
            raise EmbeddingError("Simulated embedding failure")

    scorer = OverlapReranker()

    retriever = RerankingRetriever(
        HybridRetriever(worker_conn, FailingEmbeddings(MODEL)),
        scorer,
    )

    with pytest.raises(EmbeddingError):
        retriever.retrieve(
            corpus.ws,
            "refund",
            rerank=True,
        )

    assert scorer.seen == []


def test_empty_workspace_skips_scoring(seed, hybrid):
    empty = seed.tenant(provider=PROVIDER, model=MODEL)
    scorer = OverlapReranker()

    result = RerankingRetriever(
        hybrid,
        scorer,
    ).retrieve(
        empty.ws,
        "refund",
        rerank=True,
    )

    assert result.hits == []
    assert result.stats.pool_received == 0
    assert result.stats.scored == 0
    assert result.stats.model_init_ms == 0.0
    assert scorer.seen == []
