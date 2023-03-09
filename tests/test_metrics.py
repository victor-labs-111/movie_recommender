import math

import pytest

from recsys.metrics import catalogue_coverage, ndcg_at_k, recall_at_k


def test_hand_scored_top3():
    # two positives (b, d), only b is retrieved, at rank 2
    ranked = ["a", "b", "c"]
    pos = {"b", "d"}
    assert recall_at_k(ranked, pos, 3) == pytest.approx(0.5)
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(ranked, pos, 3) == pytest.approx(expected)
    assert ndcg_at_k(ranked, pos, 3) == pytest.approx(0.38685280723454163)


def test_perfect_ranking():
    assert ndcg_at_k([1, 2, 3], {1, 2}, 3) == pytest.approx(1.0)
    assert recall_at_k([1, 2, 3], {1, 2}, 3) == 1.0


def test_more_positives_than_k():
    # idcg only counts k slots, so filling all of them is still ndcg 1
    assert ndcg_at_k([1, 2], {1, 2, 3, 4}, 2) == pytest.approx(1.0)
    assert recall_at_k([1, 2], {1, 2, 3, 4}, 2) == 0.5


def test_only_top_k_counts():
    assert recall_at_k([9, 8, 1], {1}, 2) == 0.0
    assert ndcg_at_k([9, 8, 1], {1}, 2) == 0.0


def test_short_list():
    # fewer than k recommendations (user ran out of unseen items)
    assert recall_at_k([1], {1, 2}, 10) == 0.5


def test_no_positives_raises():
    with pytest.raises(ValueError):
        recall_at_k([1, 2], set(), 2)
    with pytest.raises(ValueError):
        ndcg_at_k([1, 2], set(), 2)


def test_coverage():
    assert catalogue_coverage([[1, 2], [2, 3]], 6) == pytest.approx(0.5)
    assert catalogue_coverage([], 6) == 0.0
    assert catalogue_coverage([[1]], 0) == 0.0
