"""Day 7: vector search over real ingested data (toy corpus) and over synthetic multi-tenant data (filtered recall)."""
import random
import uuid

import pytest

from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.providers.embeddings import FakeEmbeddings, HashingEmbeddings
from evalrag_ai.retrieval import (
    EmbeddingModelMismatch, IndexConfigNotFound, InvalidQuery, SearchTimeout, VectorRetriever, vector_search,
)
from evalrag_ai.retrieval.recall import clustered_vectors, exact_truth, make_centers, recall_point
from evalrag_ai.retrieval.vector import _EXACT, vector_literal
from evalrag_ai.worker.handlers.ingest_document import Deps
from evalrag_ai.worker.main import run_worker
from helpers.vectors import seed_vectors

pytestmark = pytest.mark.integration

PROVIDER, MODEL = "hashing", "hash-768"

TOY = {
    "postgres-rls.txt": "Row level security in PostgreSQL lets a policy decide which rows each tenant can read. The policy compares the workspace "
                        "column with a session setting, so one tenant can never see another tenant's rows.",
    "kubernetes.txt": "A Kubernetes pod runs one or more containers that share a network namespace. The scheduler places each pod on a node "
                      "and the kubelet keeps its containers running.",
    "carbonara.txt": "Spaghetti carbonara is made with eggs, pecorino cheese, guanciale and black pepper. The sauce is built off the heat "
                     "so the eggs turn creamy instead of scrambling.",
    "solar.txt": "Solar panels convert sunlight into electricity using photovoltaic cells. An inverter turns the direct current into "
                 "alternating current for the house.",
    "chess.txt": "The Sicilian Defence is a chess opening that begins with white pawn to e4 and black pawn to c5. It leads to sharp "
                 "unbalanced positions where black fights for the centre.",
    "vaccines.txt": "A vaccine trains the immune system to recognise a pathogen by showing it a harmless piece of the virus. Memory cells "
                    "then respond quickly if the real infection arrives.",
}
QUESTIONS = [
    ("How does row level security keep each tenant's rows private?", "postgres-rls.txt"),
    ("What does a pod run and who schedules it onto a node?", "kubernetes.txt"),
    ("Which ingredients go into the carbonara sauce?", "carbonara.txt"),
    ("How do photovoltaic cells and the inverter produce electricity?", "solar.txt"),
    ("Which moves define the Sicilian opening in chess?", "chess.txt"),
    ("How does a vaccine teach the immune system about a virus?", "vaccines.txt"),
]


@pytest.fixture()
def hdeps(settings, s3):
    st = settings.model_copy(update={"embedding_provider": PROVIDER, "embedding_model": MODEL})
    return st, Deps(st, s3, HashingEmbeddings(MODEL))


@pytest.fixture()
def toy(seed, hdeps):
    """A workspace whose six toy documents went through the REAL ingestion worker (parse, chunk, embed, store)."""
    st, deps = hdeps
    t = seed.tenant(provider=PROVIDER, model=MODEL)
    docs = {name: seed.document(t, text.encode(), filename=name)[0] for name, text in TOY.items()}
    assert run_worker(st, deps, once=True, worker_id="w-toy", workspace_ids=[t.ws]) == len(TOY)
    return t, docs


def _count(owner, t) -> int:
    with tenant_tx(owner, t.ws):
        return owner.execute("SELECT count(*) n FROM chunk_embeddings WHERE index_config_id = %s", (t.cfg,)).fetchone()["n"]


@pytest.fixture()
def retriever(worker_conn):
    return VectorRetriever(worker_conn, HashingEmbeddings(MODEL))


def test_every_toy_question_returns_its_document_first(toy, retriever):
    t, docs = toy
    for question, expected in QUESTIONS:
        res = retriever.retrieve(t.ws, question, top_k=3)
        assert res.hits[0].filename == expected, question
        assert res.hits[0].document_id == docs[expected]


def test_hit_shape_ordering_and_offsets(toy, retriever):
    t, _ = toy
    res = retriever.retrieve(t.ws, "carbonara eggs pecorino", top_k=4)
    assert [h.rank for h in res.hits] == [1, 2, 3, 4]
    dist = [h.distance for h in res.hits]
    assert dist == sorted(dist) and 0.0 <= dist[0] < dist[-1] <= 2.0
    assert all(abs(h.score - (1 - h.distance)) < 1e-12 for h in res.hits)
    top = res.hits[0]
    assert TOY["carbonara.txt"][top.char_start:top.char_end].strip() in top.content or top.content.strip() in TOY["carbonara.txt"]
    assert top.char_end > top.char_start and top.ordinal == 0


def test_small_scope_is_searched_exactly_and_matches_forced_exact(toy, retriever, owner):
    t, _ = toy
    n_chunks = _count(owner, t)
    auto = retriever.retrieve(t.ws, "photovoltaic electricity", top_k=5)
    exact = retriever.retrieve(t.ws, "photovoltaic electricity", top_k=5, strategy="exact")
    assert auto.stats.strategy == "exact" and auto.stats.reason == "small-set" and auto.stats.candidates_in_scope == n_chunks
    assert [h.chunk_id for h in auto.hits] == [h.chunk_id for h in exact.hits]


def test_top_k_larger_than_corpus_returns_everything_once(toy, retriever, owner):
    t, _ = toy
    n_chunks = _count(owner, t)
    res = retriever.retrieve(t.ws, "anything about food", top_k=50)
    assert len(res.hits) == n_chunks and len({h.chunk_id for h in res.hits}) == n_chunks >= len(TOY)
