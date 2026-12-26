"""Day 9 unit tests: no database, no model. A fake HybridRetriever records how it is called."""
import math
import sys
import time
from uuid import uuid4

import pytest

from evalrag_ai.retrieval import InvalidQuery, RetrievalError
from evalrag_ai.retrieval.hybrid_types import HybridResult, HybridStats, RetrievedChunk
from evalrag_ai.retrieval.rerank import MAX_PASSAGE_CHARS, RerankError, RerankingRetriever, validate_scores
from helpers.rerankers import BrokenReranker, ConstantReranker, OverlapReranker, ScriptedReranker, SlowReranker

WS = uuid4()


def chunk(i, content="x"):
    return RetrievedChunk(rank=i, chunk_id=uuid4(), document_id=uuid4(), filename=f"d{i}.txt", ordinal=0, content=content, char_start=0, char_end=len(content),
                          page_start=None, page_end=None, score=1.0 / i)


class FakeHybrid:
    def __init__(self, n=10, contents=None):
        self.n, self.contents, self.calls = n, contents, []

    def retrieve(self, ws, q, *, mode="hybrid", top_k=5, candidates=50, index_config_id=None):
        self.calls.append(dict(mode=mode, top_k=top_k, candidates=candidates))
        hits = [chunk(i, (self.contents or {}).get(i, "x")) for i in range(1, min(self.n, top_k) + 1)]  # truncates exactly like the real one
        return HybridResult(hits, HybridStats(mode, candidates, None, None, 0, 0, 0, 60, 1.5))


def rr(reranker, n=10, pool=5, contents=None):
    h = FakeHybrid(n, contents)
    return RerankingRetriever(h, reranker, pool=pool), h


# ---- the pool is fetched before truncation ----------------------------------------------------------------------------

def test_hybrid_is_asked_for_the_whole_pool_not_for_top_k():
    r, h = rr(ConstantReranker(), n=100, pool=30)
    res = r.retrieve(WS, "q", top_k=3, candidates=10, rerank=True)
    assert h.calls == [dict(mode="hybrid", top_k=30, candidates=30)]  # candidates widened so the pool can be filled
    assert len(res.hits) == 3 and res.stats.pool_requested == 30 and res.stats.pool_received == 30 and res.stats.scored == 30


def test_top_k_larger_than_pool_widens_the_pool():
    r, h = rr(ConstantReranker(), n=100, pool=5)
    res = r.retrieve(WS, "q", top_k=8, rerank=True)
    assert h.calls[0]["top_k"] == 8 and len(res.hits) == 8 and res.stats.pool_requested == 8


def test_pool_override_per_call_and_candidates_are_kept_when_larger():
    r, h = rr(ConstantReranker(), n=300, pool=5)
    r.retrieve(WS, "q", top_k=2, pool=20, candidates=90, rerank=True)
    assert h.calls[0] == dict(mode="hybrid", top_k=20, candidates=90)


def test_rerank_off_is_the_day8_call_and_loads_nothing():
    rer = ScriptedReranker([9, 9, 9])
    r, h = rr(rer, n=100, pool=30)
    res = r.retrieve(WS, "q", top_k=4, candidates=50, rerank=False)
    assert h.calls == [dict(mode="hybrid", top_k=4, candidates=50)] and rer.calls == 0
    assert [x.rank for x in res.hits] == [1, 2, 3, 4] and all(x.rerank_score is None and x.rank_delta == 0 for x in res.hits)
    assert res.stats.reranked is False and res.stats.model is None and res.stats.rerank_ms == 0.0


def test_rerank_off_works_without_a_reranker():
    RerankingRetriever(FakeHybrid(), None).retrieve(WS, "q", rerank=False)
    with pytest.raises(InvalidQuery):
        RerankingRetriever(FakeHybrid(), None).retrieve(WS, "q", rerank=True)


def test_pool_smaller_than_available_results_reports_it():
    r, _ = rr(ConstantReranker(), n=4, pool=50)
    s = r.retrieve(WS, "q", top_k=2, rerank=True).stats
    assert s.pool_requested == 50 and s.pool_received == 4 and s.scored == 4


# ---- ordering ---------------------------------------------------------------------------------------------------------

def test_sorted_by_score_and_deltas_are_consistent():
    r, _ = rr(ScriptedReranker([0.1, 0.9, 0.5, 0.7]), n=4, pool=4)
    res = r.retrieve(WS, "q", top_k=3, rerank=True)
    assert [h.filename for h in res.hits] == ["d2.txt", "d4.txt", "d3.txt"]
    assert [(h.rank, h.hybrid_rank, h.rank_delta) for h in res.hits] == [(1, 2, 1), (2, 4, 2), (3, 3, 0)]
    assert res.stats.moved == 2 and all(h.chunk.rank == h.hybrid_rank for h in res.hits)


def test_ties_keep_hybrid_order_and_all_equal_scores_change_nothing():
    r, _ = rr(ConstantReranker(), n=10, pool=10)
    res = r.retrieve(WS, "q", top_k=6, rerank=True)
    assert [h.hybrid_rank for h in res.hits] == [1, 2, 3, 4, 5, 6] and res.stats.moved == 0
    r2, _ = rr(ScriptedReranker([1, 2, 2, 2, 1]), n=5, pool=5)
    assert [h.hybrid_rank for h in r2.retrieve(WS, "q", top_k=5, rerank=True).hits] == [2, 3, 4, 1, 5]


def test_a_lower_pool_result_can_reach_rank_one_after_truncation_would_have_removed_it():
    scores = [0.0] * 9 + [1.0]
    r, _ = rr(ScriptedReranker(scores), n=10, pool=10)
    res = r.retrieve(WS, "q", top_k=3, rerank=True)
    assert res.hits[0].hybrid_rank == 10 and res.hits[0].rank_delta == 9 and len(res.hits) == 3


def test_empty_pool_does_not_call_the_reranker():
    rer = ScriptedReranker([])
    r, _ = rr(rer, n=0)
    res = r.retrieve(WS, "q", rerank=True)
    assert res.hits == [] and rer.calls == 0 and res.stats.scored == 0


def test_passages_are_capped_and_the_cut_is_counted():
    long = "a" * (MAX_PASSAGE_CHARS + 500)
    rer = OverlapReranker()
    r, _ = rr(rer, n=3, pool=3, contents={1: long, 2: "short", 3: long})
    res = r.retrieve(WS, "q", rerank=True)
    assert res.stats.truncated_passages == 2 and max(len(p) for p in rer.seen[0]) == MAX_PASSAGE_CHARS
    assert res.hits[0].chunk.content in (long, "short") and any(len(h.chunk.content) > MAX_PASSAGE_CHARS for h in res.hits)  # returned text is never cut


def test_latency_is_recorded():
    r, _ = rr(SlowReranker(0.03), n=5, pool=5)
    s = r.retrieve(WS, "q", rerank=True).stats
    assert s.rerank_ms >= 25 and s.total_ms >= s.rerank_ms and s.retrieval_ms == 1.5 and s.model == "simulated-constant"


# ---- validation and failure -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kw", [dict(top_k=0), dict(top_k=201), dict(pool=0), dict(pool=201)])
def test_bad_arguments(kw):
    r, _ = rr(ConstantReranker())
    with pytest.raises(InvalidQuery):
        r.retrieve(WS, "q", **kw, rerank=True)


def test_bad_constructor_arguments():
    with pytest.raises(InvalidQuery):
        RerankingRetriever(FakeHybrid(), ConstantReranker(), pool=0)
    with pytest.raises(InvalidQuery):
        RerankingRetriever(FakeHybrid(), ConstantReranker(), max_passage_chars=0)


@pytest.mark.parametrize("bad", [lambda n: [0.1] * (n - 1), lambda n: [0.1] * (n + 1), lambda n: [math.nan] * n, lambda n: [math.inf] * n,
                                  lambda n: [True] * n, lambda n: ["0.5"] * n, lambda n: [None] * n, 7])
def test_unusable_scores_raise(bad):
    r, _ = rr(BrokenReranker(result=bad), n=4, pool=4)
    with pytest.raises(RerankError):
        r.retrieve(WS, "q", rerank=True)


def test_reranker_exceptions_become_rerank_error_without_leaking_details():
    r, _ = rr(BrokenReranker(exc=RuntimeError("secret path /home/x/model.bin")), n=3, pool=3)
    with pytest.raises(RerankError) as e:
        r.retrieve(WS, "q", rerank=True)
    assert "secret" not in str(e.value) and "RuntimeError" in str(e.value) and isinstance(e.value, RetrievalError)


def test_rerank_error_from_the_reranker_passes_through_unchanged():
    r, _ = rr(BrokenReranker(exc=RerankError("model missing")), n=3, pool=3)
    with pytest.raises(RerankError, match="model missing"):
        r.retrieve(WS, "q", rerank=True)


def test_validate_scores_converts_ints_to_floats():
    assert validate_scores([1, 2.5], 2) == [1.0, 2.5]




def test_reranking_is_disabled_by_default():
    scorer = ScriptedReranker([1, 1, 1])
    retriever, hybrid = rr(scorer, n=10, pool=8)

    result = retriever.retrieve(WS, "question", top_k=3)

    assert scorer.calls == 0
    assert hybrid.calls[0]["top_k"] == 3
    assert not result.stats.reranked
    assert all(hit.rerank_score is None for hit in result.hits)


@pytest.mark.parametrize("overrides", [
    {"candidates": 0},
    {"candidates": 201},
    {"candidates": True},
    {"candidates": 1.5},
    {"pool": True},
    {"pool": 1.5},
    {"top_k": True},
    {"top_k": 1.5},
    {"rerank": "yes"},
    {"mode": "magic"},
])
def test_invalid_requests_are_rejected_before_retrieval(overrides):
    retriever, hybrid = rr(ConstantReranker())

    kwargs = {"rerank": True, **overrides}

    with pytest.raises(InvalidQuery):
        retriever.retrieve(WS, "question", **kwargs)

    assert hybrid.calls == []


@pytest.mark.parametrize("kwargs", [
    {"pool": True},
    {"pool": 1.5},
    {"max_passage_chars": True},
    {"max_passage_chars": 1.5},
    {"max_passage_chars": -1},
])
def test_constructor_requires_positive_integers(kwargs):
    with pytest.raises(InvalidQuery):
        RerankingRetriever(FakeHybrid(), ConstantReranker(), **kwargs)


@pytest.mark.parametrize("question", [
    None,
    42,
    "",
    "\x00",
    "x" * 8001,
])
def test_invalid_question_is_rejected_before_retrieval(question):
    retriever, hybrid = rr(ConstantReranker())

    with pytest.raises(InvalidQuery):
        retriever.retrieve(WS, question, rerank=True)

    assert hybrid.calls == []


@pytest.mark.parametrize("scores", [
    {"score": 1},
    "1",
    [10 ** 400],
])
def test_malformed_and_overflowing_scores_are_rejected(scores):
    with pytest.raises(RerankError):
        validate_scores(scores, 1)


def test_unexpected_provider_exception_context_is_suppressed():
    scorer = BrokenReranker(
        exc=RuntimeError("private provider detail")
    )

    retriever, _ = rr(scorer)

    with pytest.raises(RerankError) as exc:
        retriever.retrieve(WS, "question", rerank=True)

    assert exc.value.__suppress_context__
    assert "private provider detail" not in str(exc.value)


def test_invalid_provider_contract_is_rejected_before_retrieval():
    hybrid = FakeHybrid()
    retriever = RerankingRetriever(hybrid, object())

    with pytest.raises(RerankError):
        retriever.retrieve(WS, "question", rerank=True)

    assert hybrid.calls == []


def test_cold_and_warm_model_timings_are_recorded_separately():
    import time

    from evalrag_ai.retrieval.cross_encoder import CrossEncoderReranker

    class FakeModel:
        def predict(self, pairs, **kwargs):
            time.sleep(0.01)
            return [0.5] * len(pairs)

    def loader(*args, **kwargs):
        time.sleep(0.02)
        return FakeModel()

    scorer = CrossEncoderReranker(loader=loader)
    retriever, _ = rr(scorer, n=5, pool=5)

    cold = retriever.retrieve(WS, "question", rerank=True)
    warm = retriever.retrieve(WS, "question", rerank=True)

    assert cold.stats.model_init_ms >= 15.0
    assert warm.stats.model_init_ms == 0.0

    assert cold.stats.scoring_ms >= 5.0
    assert warm.stats.scoring_ms >= 5.0

    assert cold.stats.rerank_ms >= cold.stats.model_init_ms
    assert cold.stats.rerank_ms >= cold.stats.scoring_ms
    assert cold.stats.total_ms >= cold.stats.rerank_ms


@pytest.mark.parametrize("enabled,count", [
    (False, 10),
    (True, 0),
])
def test_disabled_or_empty_reranking_never_initializes_model(
    enabled, count
):
    class UnusedProvider(ConstantReranker):
        def prepare(self):
            pytest.fail("Model initialization should not happen")

        def score(self, query, passages):
            pytest.fail("Model scoring should not happen")

    retriever, _ = rr(UnusedProvider(), n=count)

    result = retriever.retrieve(
        WS,
        "question",
        rerank=enabled,
    )

    assert result.stats.model_init_ms == 0.0
    assert result.stats.scoring_ms == 0.0


@pytest.mark.parametrize("value", [
    -1,
    float("nan"),
    float("inf"),
    True,
    "invalid",
    None,
])
def test_invalid_initialization_timings_are_rejected(value):
    class BadTimingProvider(ConstantReranker):
        def prepare(self):
            return value

    retriever, _ = rr(BadTimingProvider())

    with pytest.raises(RerankError):
        retriever.retrieve(WS, "question", rerank=True)


def test_initialization_failure_is_redacted():
    class FailingProvider(ConstantReranker):
        def prepare(self):
            raise RuntimeError("private initialization detail")

    retriever, _ = rr(FailingProvider())

    with pytest.raises(RerankError) as exc:
        retriever.retrieve(WS, "question", rerank=True)

    assert "private initialization detail" not in str(exc.value)
    assert exc.value.__suppress_context__


def test_comparison_retrieves_once_and_reuses_same_candidate_pool():
    scorer = ScriptedReranker([
        1, 8, 3, 4, 5, 6, 7, 2, 0, 9
    ])

    retriever, hybrid = rr(scorer, n=10, pool=10)

    pair = retriever.compare(
        WS,
        "question",
        top_k=3,
        candidates=5,
    )

    assert len(hybrid.calls) == 1
    assert scorer.calls == 1

    assert [h.filename for h in pair.baseline.hits] == [
        "d1.txt", "d2.txt", "d3.txt"
    ]

    assert [h.filename for h in pair.reranked.hits] == [
        "d10.txt", "d2.txt", "d7.txt"
    ]

    assert pair.baseline.hits[1].chunk is pair.reranked.hits[1].chunk

    assert pair.baseline.stats.hybrid is pair.reranked.stats.hybrid

    assert pair.baseline.stats.pool_received == 10
    assert pair.reranked.stats.scored == 10


def test_equal_scores_preserve_paired_baseline_exactly():
    retriever, _ = rr(ConstantReranker(), n=10, pool=10)

    pair = retriever.compare(WS, "question", top_k=3)

    assert [
        h.chunk.chunk_id for h in pair.baseline.hits
    ] == [
        h.chunk.chunk_id for h in pair.reranked.hits
    ]

    assert pair.reranked.stats.moved == 0


def test_comparison_widens_pool_to_top_k():
    retriever, hybrid = rr(ConstantReranker(), n=10, pool=2)

    pair = retriever.compare(
        WS,
        "question",
        top_k=6,
        candidates=3,
    )

    assert hybrid.calls == [{
        "mode": "hybrid",
        "top_k": 6,
        "candidates": 6,
    }]

    assert pair.baseline.stats.pool_configured == 2
    assert pair.reranked.stats.pool_requested == 6


def test_comparison_requires_a_reranker_before_database_access():
    hybrid = FakeHybrid()
    retriever = RerankingRetriever(hybrid)

    with pytest.raises(InvalidQuery):
        retriever.compare(WS, "question")

    assert hybrid.calls == []


def test_comparison_skips_model_for_empty_pool():
    scorer = ScriptedReranker([])
    retriever, hybrid = rr(scorer, n=0)

    pair = retriever.compare(WS, "question")

    assert len(hybrid.calls) == 1
    assert scorer.calls == 0
    assert pair.baseline.hits == []
    assert pair.reranked.hits == []


def test_comparison_does_not_hide_scoring_failure():
    scorer = BrokenReranker(
        result=lambda n: [float("nan")] * n
    )

    retriever, hybrid = rr(scorer)

    with pytest.raises(RerankError):
        retriever.compare(WS, "question")

    assert len(hybrid.calls) == 1


def test_comparison_validates_options_before_retrieval():
    retriever, hybrid = rr(ConstantReranker())

    with pytest.raises(InvalidQuery):
        retriever.compare(WS, "question", candidates=0)

    assert hybrid.calls == []
