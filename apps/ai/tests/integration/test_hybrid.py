"""Database-backed hybrid retrieval integration tests."""
import pytest

from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.providers.embeddings import HashingEmbeddings
from evalrag_ai.retrieval.errors import (
    EmbeddingModelMismatch,
    IndexConfigNotFound,
    InvalidQuery,
)
from evalrag_ai.retrieval.hybrid import HybridRetriever
from evalrag_ai.worker.handlers.ingest_document import Deps
from evalrag_ai.worker.main import run_worker
from helpers.semantic import ConceptEmbeddings
from helpers.hybrid_corpus import CORPUS, PROVIDER, MODEL, corpus

pytestmark = pytest.mark.integration

@pytest.fixture()
def retriever(worker_conn):
    return HybridRetriever(worker_conn, ConceptEmbeddings(MODEL))


def names(res):
    return [h.filename for h in res.hits]


def test_hybrid_attributes_each_result_to_the_searches_that_found_it(corpus, retriever):
    res = retriever.retrieve(corpus.ws, "payment gateway timed out E-4417", mode="hybrid", top_k=3)
    top = res.hits[0]
    assert top.filename == "payment-error.txt" and top.vector_rank is not None and top.fts_rank is not None and top.fts_match == "strict"
    assert res.stats.mode == "hybrid" and res.stats.rrf_k == 60 and res.stats.overlap >= 1 and res.stats.vector and res.stats.fts
    assert [h.rank for h in res.hits] == [1, 2, 3] and res.hits[0].score >= res.hits[1].score >= res.hits[2].score


def test_single_modes_report_only_their_own_signals(corpus, retriever):
    v = retriever.retrieve(corpus.ws, "refund purchase", mode="vector", top_k=2).hits[0]
    f = retriever.retrieve(corpus.ws, "refund purchase", mode="fts", top_k=2).hits[0]
    assert v.filename == f.filename == "refunds.txt"
    assert v.vector_rank == 1 and v.fts_rank is None and 0 < v.score <= 1
    assert f.fts_rank == 1 and f.vector_rank is None and f.vector_distance is None


def test_hybrid_falls_back_to_vectors_when_keywords_match_nothing(corpus, retriever):
    res = retriever.retrieve(corpus.ws, "the of and", mode="hybrid", top_k=3)  # only stop words
    assert res.stats.fts_hits == 0 and res.stats.fts.mode == "empty" and len(res.hits) == 3 and all(h.fts_rank is None for h in res.hits)


def test_fts_mode_works_without_an_embedder_but_other_modes_refuse(corpus, worker_conn):
    keyword_only = HybridRetriever(worker_conn, None)
    assert keyword_only.retrieve(corpus.ws, "refund", mode="fts", top_k=1).hits[0].filename == "refunds.txt"
    for mode in ("vector", "hybrid"):
        with pytest.raises(InvalidQuery):
            keyword_only.retrieve(corpus.ws, "refund", mode=mode)


def test_wrong_embedder_is_refused_in_vector_and_hybrid_but_not_in_fts(corpus, worker_conn):
    r = HybridRetriever(worker_conn, HashingEmbeddings("other"))
    for mode in ("vector", "hybrid"):
        with pytest.raises(EmbeddingModelMismatch):
            r.retrieve(corpus.ws, "refund", mode=mode)
    assert r.retrieve(corpus.ws, "refund", mode="fts").hits


def test_unknown_recipe_and_bad_arguments(corpus, seed, retriever):
    other = seed.tenant(provider=PROVIDER, model=MODEL)
    for mode in ("vector", "fts", "hybrid"):
        with pytest.raises(IndexConfigNotFound):
            retriever.retrieve(corpus.ws, "refund", mode=mode, index_config_id=other.cfg)
    for bad in ({"mode": "magic"}, {"top_k": 0}, {"top_k": 201}, {"candidates": 0}):
        with pytest.raises(InvalidQuery):
            retriever.retrieve(corpus.ws, "refund", **bad)
    for q in ("", "  "):
        with pytest.raises(InvalidQuery):
            retriever.retrieve(corpus.ws, q)


def test_top_k_larger_than_candidates_is_honoured(corpus, retriever):
    res = retriever.retrieve(corpus.ws, "error", mode="hybrid", top_k=6, candidates=2)
    assert len(res.hits) == 6 and res.stats.candidates == 6


def test_hybrid_never_leaks_another_tenant(seed, corpus, settings, s3, retriever):
    st = settings.model_copy(update={"embedding_provider": PROVIDER, "embedding_model": MODEL})
    other = seed.tenant(provider=PROVIDER, model=MODEL)
    for name, text in CORPUS.items():
        seed.document(other, text.encode(), filename="x-" + name)
    assert run_worker(st, Deps(st, s3, ConceptEmbeddings(MODEL)), once=True, worker_id="w-x", workspace_ids=[other.ws]) == len(CORPUS)
    assert all(not n.startswith("x-") for n in names(retriever.retrieve(corpus.ws, "refund error shipping", mode="hybrid", top_k=20)))


def test_weights_let_one_signal_dominate(corpus, worker_conn):
    q = "What does E-4417 mean?"
    only_vec = HybridRetriever(worker_conn, ConceptEmbeddings(MODEL), fts_weight=0.0).retrieve(corpus.ws, q, mode="hybrid", top_k=5)
    plain_vec = HybridRetriever(worker_conn, ConceptEmbeddings(MODEL)).retrieve(corpus.ws, q, mode="vector", top_k=5)
    assert names(only_vec) == names(plain_vec)
    only_fts = HybridRetriever(worker_conn, ConceptEmbeddings(MODEL), vector_weight=0.0).retrieve(corpus.ws, q, mode="hybrid", top_k=1)
    assert names(only_fts) == ["payment-error.txt"]


def test_embedder_failure_is_not_silently_hidden(corpus, worker_conn):
    class FailingEmbeddings(ConceptEmbeddings):
        def embed_query(self, text):
            raise RuntimeError("Simulated embedding provider failure")

    retriever = HybridRetriever(
        worker_conn,
        FailingEmbeddings(MODEL),
    )

    with pytest.raises(RuntimeError, match="Simulated embedding"):
        retriever.retrieve(corpus.ws, "refund", mode="hybrid")

    # Keyword-only retrieval does not contact the provider.
    result = retriever.retrieve(corpus.ws, "refund", mode="fts")
    assert result.hits[0].filename == "refunds.txt"

def test_zero_vector_weight_does_not_pad_fts_results(corpus, worker_conn):
    retriever = HybridRetriever(
        worker_conn,
        ConceptEmbeddings(MODEL),
        vector_weight=0.0,
    )

    result = retriever.retrieve(
        corpus.ws,
        "the of and",
        mode="hybrid",
        top_k=3,
    )

    assert result.stats.vector_hits > 0
    assert result.stats.fts_hits == 0
    assert result.hits == []

def test_deleted_documents_are_excluded_in_every_mode(
    corpus, retriever, owner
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
        result = retriever.retrieve(
            corpus.ws,
            "refund purchase",
            mode=mode,
        )

        assert "refunds.txt" not in names(result)


def test_recipes_are_isolated_within_the_same_workspace(
    corpus, seed, settings, s3, owner, retriever
):
    import secrets

    with tenant_tx(owner, corpus.ws):
        alternate_cfg = owner.execute(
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
            VALUES (
                %s, 'alternate recipe', 'recursive',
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

    alternate_tenant = type(corpus)(
        corpus.ws,
        corpus.user,
        alternate_cfg,
    )

    alternate_doc, _ = seed.document(
        alternate_tenant,
        b"Alternate refund policy for purchases and billing requests.",
        filename="alternate-refunds.txt",
    )

    st = settings.model_copy(
        update={
            "embedding_provider": PROVIDER,
            "embedding_model": MODEL,
        }
    )

    assert run_worker(
        st,
        Deps(st, s3, ConceptEmbeddings(MODEL)),
        once=True,
        worker_id="w-alternate-recipe",
        workspace_ids=[corpus.ws],
    ) == 1

    for mode in ("vector", "fts", "hybrid"):
        default_result = retriever.retrieve(
            corpus.ws,
            "refund",
            mode=mode,
            top_k=20,
        )

        alternate_result = retriever.retrieve(
            corpus.ws,
            "refund",
            mode=mode,
            index_config_id=alternate_cfg,
            top_k=20,
        )

        assert "refunds.txt" in names(default_result)

        assert all(
            hit.document_id != alternate_doc
            for hit in default_result.hits
        )

        assert {
            hit.document_id
            for hit in alternate_result.hits
        } == {alternate_doc}
