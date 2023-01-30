import math

import pytest

from recsys.metrics import ndcg_at_k, recall_at_k


def test_hand_scored_top3():
    # two positives (b and d), only b is in the list, at rank 2
    ranked = ['a', 'b', 'c']
    pos = {'b', 'd'}
    assert recall_at_k(ranked, pos, 3) == pytest.approx(0.5)
    # dcg = 1/log2(3), ideal = both positives at the top = 1 + 1/log2(3)
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(ranked, pos, 3) == pytest.approx(expected)


def test_perfect():
    assert ndcg_at_k([1, 2, 3], {1, 2, 3}, 3) == pytest.approx(1.0)
    assert recall_at_k([1, 2, 3], {1, 2, 3}, 3) == 1.0


def test_miss():
    assert recall_at_k([9, 8, 1], {1}, 2) == 0.0


def test_more_positives_than_k():
    assert ndcg_at_k([1, 2], {1, 2, 3, 4}, 2) == pytest.approx(1.0)


def test_coverage():
    from recsys.metrics import catalogue_coverage
    assert catalogue_coverage([[1, 2], [2, 3]], 6) == pytest.approx(0.5)
