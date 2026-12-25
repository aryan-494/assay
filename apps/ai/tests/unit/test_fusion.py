import pytest

from evalrag_ai.retrieval import InvalidQuery
from evalrag_ai.retrieval.fusion import rrf


def test_rrf_matches_hand_computed_scores():
    out = rrf({"v": ["a", "b", "c"], "f": ["b", "d", "a"]}, k=60)
    score = {f.key: f.score for f in out}
    assert score["a"] == pytest.approx(1 / 61 + 1 / 63)
    assert score["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert score["c"] == pytest.approx(1 / 63)
    assert score["d"] == pytest.approx(1 / 62)
    assert [f.key for f in out] == ["b", "a", "d", "c"]
    assert out[0].ranks == {"v": 2, "f": 1}


def test_item_in_both_lists_beats_items_in_one():
    assert rrf({"v": ["x", "shared"], "f": ["y", "shared"]})[0].key == "shared"


def test_single_list_keeps_its_order_and_empty_inputs_are_fine():
    assert [f.key for f in rrf({"v": [3, 1, 2]})] == [3, 1, 2]
    assert rrf({}) == [] and rrf({"v": [], "f": []}) == []


def test_duplicates_in_one_list_count_once_at_their_best_position():
    out = rrf({"v": ["a", "b", "a"]}, k=60)
    assert {f.key: f.ranks["v"] for f in out} == {"a": 1, "b": 2}
    assert out[0].score == pytest.approx(1 / 61)


def test_ties_are_broken_deterministically_by_best_rank_then_key():
    # a and b both score 1/61 + 1/62; a has the better single rank? both have rank 1 once, so the key decides
    out = rrf({"v": ["a", "b"], "f": ["b", "a"]})
    assert [f.key for f in out] == ["a", "b"]
    assert [f.key for f in rrf({"v": ["a"], "f": ["b"]})] == ["a", "b"]  # equal scores, equal best rank: text order


def test_weights_shift_the_result_and_zero_weight_ignores_a_list():
    base = rrf({"v": ["a"], "f": ["b"]}, weights={"v": 1.0, "f": 2.0})
    assert [f.key for f in base] == ["b", "a"]
    assert [f.key for f in rrf({"v": ["a"], "f": ["b"]}, weights={"f": 0.0})][0] == "a"


def test_k_changes_how_much_top_ranks_dominate():
    near = rrf({"v": ["a"]}, k=1)[0].score
    far = rrf({"v": ["a"]}, k=1000)[0].score
    assert near == pytest.approx(0.5) and far == pytest.approx(1 / 1001)


@pytest.mark.parametrize("kwargs", [{"k": 0}, {"k": -5}, {"weights": {"v": -1.0}}])
def test_invalid_parameters(kwargs):
    with pytest.raises(InvalidQuery):
        rrf({"v": ["a"]}, **kwargs)



def test_zero_weight_completely_excludes_inactive_ranking():
    result = rrf(
        {"vector": ["a", "b"], "fts": ["c", "a"]},
        weights={"fts": 0.0},
    )

    assert [hit.key for hit in result] == ["a", "b"]
    assert result[0].ranks == {"vector": 1}

@pytest.mark.parametrize("weight", [
    float("nan"),
    float("inf"),
    float("-inf"),
])
def test_non_finite_weights_are_rejected(weight):
    with pytest.raises(InvalidQuery):
        rrf({"vector": ["a"]}, weights={"vector": weight})

def test_all_zero_weights_are_rejected():
    with pytest.raises(InvalidQuery):
        rrf(
            {"vector": ["a"], "fts": ["b"]},
            weights={"vector": 0.0, "fts": 0.0},
        )

@pytest.mark.parametrize("k", [1.5, True])
def test_rrf_constant_must_be_an_integer(k):
    with pytest.raises(InvalidQuery):
        rrf({"vector": ["a"]}, k=k)

def test_ranking_map_order_does_not_change_results():
    rankings = {
        "vector": ["a", "b"],
        "fts": ["b", "a"],
    }

    assert rrf(rankings) == rrf(dict(reversed(list(rankings.items()))))
