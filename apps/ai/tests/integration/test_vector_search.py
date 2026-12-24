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


def test_other_tenants_never_appear(seed, toy, hdeps, retriever, worker_conn):
    st, deps = hdeps
    t, _ = toy
    other = seed.tenant(provider=PROVIDER, model=MODEL)
    for name, text in TOY.items():
        seed.document(other, text.encode(), filename=name)
    assert run_worker(st, deps, once=True, worker_id="w-other", workspace_ids=[other.ws]) == len(TOY)
    mine = {h.chunk_id for h in retriever.retrieve(t.ws, "tenant rows policy", top_k=20).hits}
    theirs = {h.chunk_id for h in retriever.retrieve(other.ws, "tenant rows policy", top_k=20).hits}
    assert mine and theirs and not (mine & theirs)
    with pytest.raises(IndexConfigNotFound):  # another workspace's recipe looks exactly like a missing one
        retriever.retrieve(t.ws, "tenant rows policy", index_config_id=other.cfg)


def test_other_recipes_in_the_same_workspace_do_not_mix(seed, toy, hdeps, retriever, owner):
    st, deps = hdeps
    t, _ = toy
    with tenant_tx(owner, t.ws):
        cfg2 = owner.execute(
            """INSERT INTO index_configs (workspace_id, name, chunk_strategy, chunk_size, chunk_overlap, embedding_provider, embedding_model,
                                          embedding_dim, config_hash) VALUES (%s, 'second', 'recursive', 128, 20, %s, %s, 768, gen_random_bytes(32)) RETURNING id""".replace(
                "gen_random_bytes(32)", "sha256(convert_to(gen_random_uuid()::text, 'UTF8'))"),
            (t.ws, PROVIDER, MODEL),
        ).fetchone()["id"]
        chunk = owner.execute("SELECT id, document_id, content, content_sha256, token_count, char_start, char_end FROM chunks WHERE workspace_id = %s LIMIT 1", (t.ws,)).fetchone()
        new_id = owner.execute(
            """INSERT INTO chunks (workspace_id, document_id, index_config_id, ordinal, content, content_sha256, token_count, char_start, char_end)
               VALUES (%s, %s, %s, 0, %s, %s, %s, %s, %s) RETURNING id""",
            (t.ws, chunk["document_id"], cfg2, chunk["content"], chunk["content_sha256"], chunk["token_count"], chunk["char_start"], chunk["char_end"]),
        ).fetchone()["id"]
        owner.execute("INSERT INTO chunk_embeddings (chunk_id, workspace_id, index_config_id, embedding) VALUES (%s, %s, %s, %s)",
                      (new_id, t.ws, cfg2, vector_literal(HashingEmbeddings(MODEL).embed_query(chunk["content"]))))
    first = retriever.retrieve(t.ws, "carbonara", top_k=20)  # default recipe
    second = retriever.retrieve(t.ws, "carbonara", index_config_id=cfg2, top_k=20)
    assert len(first.hits) >= len(TOY) and [h.chunk_id for h in second.hits] == [new_id]


def test_deleted_documents_disappear_and_do_not_shorten_results(toy, retriever, owner):
    t, docs = toy
    with tenant_tx(owner, t.ws):
        owner.execute("UPDATE documents SET deleted_at = now() WHERE id = %s", (docs["carbonara.txt"],))
    res = retriever.retrieve(t.ws, "carbonara eggs pecorino guanciale", top_k=5)
    assert "carbonara.txt" not in {h.filename for h in res.hits} and len(res.hits) == 5


def test_embedder_must_match_the_recipe(toy, worker_conn):
    t, _ = toy
    with pytest.raises(EmbeddingModelMismatch) as e:
        VectorRetriever(worker_conn, FakeEmbeddings("fake-model")).retrieve(t.ws, "anything")
    assert "hashing:hash-768:768" in str(e.value)


@pytest.mark.parametrize("question", ["", "   ", "x" * 8001])
def test_bad_questions_are_rejected(toy, retriever, question):
    with pytest.raises(InvalidQuery):
        retriever.retrieve(toy[0].ws, question)


@pytest.mark.parametrize("k", [0, -1, 201])
def test_top_k_is_bounded(toy, retriever, k):
    with pytest.raises(InvalidQuery):
        retriever.retrieve(toy[0].ws, "carbonara", top_k=k)


@pytest.mark.parametrize("bad", [[0.0] * 768, [1.0] * 767, [float("nan")] + [0.1] * 767, [float("inf")] + [0.1] * 767])
def test_bad_vectors_are_rejected_before_touching_the_database(toy, worker_conn, bad):
    t, _ = toy
    with pytest.raises(InvalidQuery):
        vector_search(worker_conn, workspace_id=t.ws, index_config_id=t.cfg, query_vector=bad)


def test_no_default_recipe_is_a_clear_error(seed, retriever, owner):
    t = seed.tenant()
    with tenant_tx(owner, t.ws):
        owner.execute("UPDATE index_configs SET is_default = false WHERE workspace_id = %s", (t.ws,))
    with pytest.raises(IndexConfigNotFound):
        retriever.retrieve(t.ws, "hello")


def test_a_blocked_search_times_out_cleanly_and_the_connection_stays_usable(toy, worker_conn, owner):
    t, _ = toy
    vec = HashingEmbeddings(MODEL).embed_query("carbonara")
    with owner.transaction():
        owner.execute("LOCK TABLE chunk_embeddings IN ACCESS EXCLUSIVE MODE")  # the search has to wait for this
        with pytest.raises(SearchTimeout):
            vector_search(worker_conn, workspace_id=t.ws, index_config_id=t.cfg, query_vector=vec, strategy="exact", timeout_ms=200)
    assert len(vector_search(worker_conn, workspace_id=t.ws, index_config_id=t.cfg, query_vector=vec, top_k=3).hits) == 3


# ---- filtered recall on synthetic multi-tenant data ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def centers():
    return make_centers(random.Random(11), 30, 768)


@pytest.fixture()
def crowded(seed, owner, centers):
    """A small tenant (30 vectors) whose vectors sit inside the same clusters as 3,000 vectors of a big tenant."""
    rng = random.Random(5)
    small = seed.tenant(provider=PROVIDER, model=MODEL)
    big = seed.tenant(provider=PROVIDER, model=MODEL)
    seed_vectors(owner, big.ws, big.user, big.cfg, clustered_vectors(rng, centers, 3000, spread=0.15))
    small_vecs = clustered_vectors(rng, centers, 30, spread=0.15)
    seed_vectors(owner, small.ws, small.user, small.cfg, small_vecs)
    owner.execute("ANALYZE chunk_embeddings")
    queries = [v for v in small_vecs[:12]]
    return small, big, queries


@pytest.fixture()
def legacy_hnsw(worker_conn, monkeypatch):
    """Exercise filtered HNSW without modern iterative scanning."""
    from evalrag_ai.retrieval import vector

    monkeypatch.setattr(
        vector, "supports_iterative_scan", lambda version: False
    )

    if vector._version_tuple(vector.pgvector_version(worker_conn)) >= (0, 8, 0):
        worker_conn.execute("SET hnsw.iterative_scan = off")
        try:
            yield
        finally:
            worker_conn.execute("RESET hnsw.iterative_scan")
    else:
        yield


def test_raw_hnsw_with_a_tenant_filter_can_return_too_few_rows(crowded, worker_conn, legacy_hnsw):
    """The reason this module exists: the index looks at the whole table first and filters afterwards."""
    small, _, queries = crowded
    raw = [len(vector_search(worker_conn, workspace_id=small.ws, index_config_id=small.cfg, query_vector=q, top_k=10, strategy="ann", ef_search=40).hits) for q in queries]
    assert min(raw) < 10, f"expected the raw index to under-return for a small tenant in a big table, got {raw}"


def test_auto_never_returns_short_and_matches_exact(crowded, worker_conn):
    small, _, queries = crowded
    truth = exact_truth(worker_conn, small.ws, small.cfg, queries, 10)
    assert all(len(t) == 10 for t in truth)
    # exact_threshold=5 pushes this 30-vector scope onto the HNSW path, so the escalation and fallback logic is what is being tested
    point = recall_point(worker_conn, small.ws, small.cfg, queries, truth, top_k=10, label="auto", strategy="auto", exact_threshold=5)
    assert point.short_rate == 0.0 and point.mean_rows == 10
    assert point.recall >= 0.99
    one = vector_search(worker_conn, workspace_id=small.ws, index_config_id=small.cfg, query_vector=queries[0], top_k=10, exact_threshold=5)
    assert one.stats.strategy in ("ann", "ann+exact-fallback") and one.stats.pgvector_version


def test_big_tenant_with_enough_data_uses_the_index_and_has_high_recall(crowded, worker_conn, centers):
    _, big, _ = crowded
    rng = random.Random(99)
    queries = clustered_vectors(rng, centers, 10, spread=0.15)
    truth = exact_truth(worker_conn, big.ws, big.cfg, queries, 10)
    point = recall_point(worker_conn, big.ws, big.cfg, queries, truth, top_k=10, label="auto", strategy="auto", exact_threshold=500)
    assert point.short_rate == 0.0 and point.recall >= 0.75  # HNSW builds are randomised: measured 0.85-0.95 across runs on this data


def _plan(conn, ws, cfg, sql, q, force=True):
    with tenant_tx(conn, ws):
        if force:  # make the planner pick HNSW whenever it legally can
            conn.execute("SELECT set_config('enable_seqscan','off',true), set_config('enable_sort','off',true), set_config('enable_bitmapscan','off',true)")
        return "\n".join(r["QUERY PLAN"] for r in conn.execute("EXPLAIN " + sql, {"q": q, "ws": ws, "cfg": cfg, "limit": 5, "fetch": 15}).fetchall())


def test_exact_query_cannot_use_the_hnsw_index_but_the_ann_query_can(crowded, worker_conn):
    """The `+ 0` in the exact ORDER BY is what makes 'exact' exact. This guards against someone 'simplifying' it away."""
    from evalrag_ai.retrieval.vector import _NEAREST, _ORDER_INDEX

    small, _, queries = crowded
    q = vector_literal(queries[0])
    assert "hnsw" not in _plan(worker_conn, small.ws, small.cfg, _EXACT, q)
    assert "hnsw" in _plan(worker_conn, small.ws, small.cfg, _NEAREST.format(order=_ORDER_INDEX), q)  # the test setup really exercises HNSW


@pytest.fixture()
def index_preferred(worker_conn):
    """Session-level planner settings that make 'auto' take the HNSW path for a crowded tenant (otherwise fresh statistics may
    steer the planner to a btree+sort plan, which is exact and would hide the logic under test)."""
    worker_conn.execute("SET enable_sort = off; SET enable_seqscan = off; SET enable_bitmapscan = off")
    yield
    worker_conn.execute("RESET enable_sort; RESET enable_seqscan; RESET enable_bitmapscan")


def test_auto_escalates_and_falls_back_when_the_index_returns_too_few(
    crowded, worker_conn, monkeypatch
):
    """Force ANN under-returning while keeping the real exact search."""
    from evalrag_ai.retrieval import vector

    small, _, queries = crowded
    original_run = vector._run
    ann_attempts = []
    exact_attempts = []

    def controlled_run(*args, **kwargs):
        if kwargs["exact"]:
            exact_attempts.append(True)
            return original_run(*args, **kwargs)

        ann_attempts.append(kwargs["ef"])
        return []

    monkeypatch.setattr(vector, "_run", controlled_run)

    res = vector_search(
        worker_conn,
        workspace_id=small.ws,
        index_config_id=small.cfg,
        query_vector=queries[0],
        top_k=10,
        exact_threshold=5,
    )

    assert len(res.hits) == 10
    assert res.stats.strategy == "ann+exact-fallback"
    assert res.stats.attempts == 4
    assert res.stats.ef_search == 1000
    assert ann_attempts == [200, 400, 800, 1000]
    assert len(exact_attempts) == 1

    exact = vector_search(
        worker_conn,
        workspace_id=small.ws,
        index_config_id=small.cfg,
        query_vector=queries[0],
        top_k=10,
        strategy="exact",
    )

    assert [h.chunk_id for h in res.hits] == [
        h.chunk_id for h in exact.hits
    ]



def test_deleted_documents_are_dropped_on_the_index_path_too(crowded, worker_conn, owner, index_preferred):
    small, _, queries = crowded
    with tenant_tx(owner, small.ws):
        owner.execute("UPDATE documents SET deleted_at = now() WHERE workspace_id = %s", (small.ws,))
    for strategy in ("auto", "ann", "exact"):
        res = vector_search(worker_conn, workspace_id=small.ws, index_config_id=small.cfg, query_vector=queries[0], top_k=10, exact_threshold=5, strategy=strategy)
        assert res.hits == [], strategy
