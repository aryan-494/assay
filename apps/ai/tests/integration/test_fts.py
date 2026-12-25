"""Database-backed full-text search integration tests."""
import pytest

from evalrag_ai.db.tenant import tenant_tx
from evalrag_ai.retrieval.errors import InvalidQuery, SearchTimeout
from evalrag_ai.retrieval.fts import fts_search
from evalrag_ai.worker.handlers.ingest_document import Deps
from evalrag_ai.worker.main import run_worker
from helpers.semantic import ConceptEmbeddings
from helpers.hybrid_corpus import CORPUS, PROVIDER, MODEL, corpus

pytestmark = pytest.mark.integration


def test_strict_keyword_match_ranks_the_chunk_with_all_words_first(corpus, worker_conn):
    hits, stats = fts_search(worker_conn, workspace_id=corpus.ws, index_config_id=corpus.cfg, query="payment gateway timed out", limit=5)
    assert hits[0].filename == "payment-error.txt" and hits[0].match == "strict" and stats.mode in ("strict", "strict+relaxed")
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1)) and all(0 <= h.score <= 1 for h in hits)


def test_relaxed_pass_rescues_a_question_with_extra_words_and_comes_after_strict(corpus, worker_conn):
    hits, stats = fts_search(worker_conn, workspace_id=corpus.ws, index_config_id=corpus.cfg, query="how long does delivery to a remote region take", limit=5)
    assert hits and hits[0].filename == "shipping.txt" and hits[0].match == "relaxed" and stats.mode == "relaxed"
    off, off_stats = fts_search(worker_conn, workspace_id=corpus.ws, index_config_id=corpus.cfg, query="how long does delivery to a remote region take", relaxed=False)
    assert off == [] and off_stats.mode == "empty"
    combined, _ = fts_search(
        worker_conn,
        workspace_id=corpus.ws,
        index_config_id=corpus.cfg,
        query="error gateway",
        limit=5,
    )
    kinds = [h.match for h in combined]
    assert kinds[0] == "strict" and "relaxed" in kinds
    assert len({h.chunk_id for h in combined}) == len(combined)
    assert kinds == sorted(kinds, key=lambda k: k != "strict")  # never a relaxed hit above a strict one


def test_a_single_shared_common_word_is_not_enough_for_a_relaxed_match(corpus, worker_conn):
    kw = dict(workspace_id=corpus.ws, index_config_id=corpus.cfg)
    # 'get' appears in the token-error document, but the other words of the question do not
    hits, _ = fts_search(worker_conn, query="How do I get my money back for something I bought?", **kw)
    assert "token-error.txt" not in [h.filename for h in hits]
    # one or two word queries still match on a single word
    assert fts_search(worker_conn, query="refund", **kw)[0] and fts_search(worker_conn, query="refund unicorn", **kw)[0]


def test_websearch_operators_work(corpus, worker_conn):
    kw = dict(workspace_id=corpus.ws, index_config_id=corpus.cfg)
    errors = {h.filename for h in fts_search(worker_conn, query="error -payment", **kw)[0]}
    assert "inventory-error.txt" in errors and "payment-error.txt" not in errors and len(errors) >= 4
    assert [h.filename for h in fts_search(worker_conn, query='"single sign-on"', **kw)[0]] == ["sso.txt"]
    assert {h.filename for h in fts_search(worker_conn, query="refund or shipping", **kw)[0]} == {"refunds.txt", "shipping.txt"}


@pytest.mark.parametrize("query", ["the of and", "!!! ???", "'; DROP TABLE chunks; --", '" unbalanced quote -', "a & b | !c <-> d", "\\x00 null", "ü ß 漢字", "(((", "-"])
def test_hostile_or_meaningless_queries_never_error(corpus, worker_conn, query):
    hits, _ = fts_search(worker_conn, workspace_id=corpus.ws, index_config_id=corpus.cfg, query=query)
    assert isinstance(hits, list)
    with tenant_tx(worker_conn, corpus.ws):  # the table is still there
        assert worker_conn.execute("SELECT count(*) n FROM chunks").fetchone()["n"] >= len(CORPUS)


@pytest.mark.parametrize("kwargs", [{"query": ""}, {"query": "   "}, {"query": "x" * 8001}, {"query": "ok", "limit": 0}, {"query": "ok", "limit": 201}])
def test_fts_rejects_bad_input(corpus, worker_conn, kwargs):
    with pytest.raises(InvalidQuery):
        fts_search(worker_conn, workspace_id=corpus.ws, index_config_id=corpus.cfg, **kwargs)


def test_fts_is_tenant_and_recipe_scoped_and_hides_deleted_documents(seed, corpus, settings, s3, worker_conn, owner):
    st = settings.model_copy(update={"embedding_provider": PROVIDER, "embedding_model": MODEL})
    other = seed.tenant(provider=PROVIDER, model=MODEL)
    seed.document(other, CORPUS["refunds.txt"].encode(), filename="their-refunds.txt")
    assert run_worker(st, Deps(st, s3, ConceptEmbeddings(MODEL)), once=True, worker_id="w-o", workspace_ids=[other.ws]) == 1
    mine = {h.filename for h in fts_search(worker_conn, workspace_id=corpus.ws, index_config_id=corpus.cfg, query="refund")[0]}
    theirs = {h.filename for h in fts_search(worker_conn, workspace_id=other.ws, index_config_id=other.cfg, query="refund")[0]}
    assert mine == {"refunds.txt"} and theirs == {"their-refunds.txt"}
    assert fts_search(worker_conn, workspace_id=corpus.ws, index_config_id=other.cfg, query="refund")[0] == []  # a foreign recipe id yields nothing
    with tenant_tx(owner, corpus.ws):
        owner.execute("UPDATE documents SET deleted_at = now() WHERE filename = 'refunds.txt' AND workspace_id = %s", (corpus.ws,))
    assert fts_search(worker_conn, workspace_id=corpus.ws, index_config_id=corpus.cfg, query="refund")[0] == []


def test_the_gin_index_the_keyword_search_relies_on_exists(owner):
    row = owner.execute("SELECT indexdef FROM pg_indexes WHERE indexname = 'chunks_fts_idx'").fetchone()
    assert row and "USING gin (fts)" in row["indexdef"]


def test_blocked_keyword_search_times_out_cleanly(corpus, worker_conn, owner):
    with owner.transaction():
        owner.execute("LOCK TABLE chunks IN ACCESS EXCLUSIVE MODE")
        with pytest.raises(SearchTimeout):
            fts_search(worker_conn, workspace_id=corpus.ws, index_config_id=corpus.cfg, query="refund", timeout_ms=200)
    assert fts_search(worker_conn, workspace_id=corpus.ws, index_config_id=corpus.cfg, query="refund")[0]




def test_relaxation_does_not_break_phrase_matching(corpus, worker_conn):
    hits, stats = fts_search(
        worker_conn,
        workspace_id=corpus.ws,
        index_config_id=corpus.cfg,
        query='"payment timed"',
    )

    assert hits == []
    assert stats.mode == "empty"

def test_actual_nul_character_is_rejected(corpus, worker_conn):
    with pytest.raises(InvalidQuery):
        fts_search(
            worker_conn,
            workspace_id=corpus.ws,
            index_config_id=corpus.cfg,
            query="refund\x00",
        )

    # Connection remains usable after rejecting invalid input.
    assert fts_search(
        worker_conn,
        workspace_id=corpus.ws,
        index_config_id=corpus.cfg,
        query="refund",
    )[0]
