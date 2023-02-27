import pytest

from recsys.split import temporal_split, to_epoch

from .conftest import T


def test_tie_goes_to_test(toy_ratings):
    s = temporal_split(toy_ratings, T, horizon_days=30)
    t = to_epoch(T)
    assert (s.train["timestamp"] < t).all()
    assert (s.test["timestamp"] >= t).all()
    # user 2 rated item 11 exactly at the cutoff
    assert ((s.test["user_id"] == 2) & (s.test["item_id"] == 11)).any()
    assert not ((s.train["user_id"] == 2) & (s.train["item_id"] == 11)).any()


def test_horizon_excludes_later_ratings(toy_ratings):
    s = temporal_split(toy_ratings, T, horizon_days=30)
    assert s.test["timestamp"].max() < to_epoch(T) + 30 * 24 * 3600
    assert len(s.train) + len(s.test) == len(toy_ratings) - 1


def test_no_overlap(toy_ratings):
    s = temporal_split(toy_ratings, T)
    assert s.train["timestamp"].max() < s.test["timestamp"].min()


def test_bad_inputs(toy_ratings):
    with pytest.raises(ValueError):
        temporal_split(toy_ratings, T, horizon_days=0)
    with pytest.raises(ValueError):
        temporal_split(toy_ratings, "1999-01-01")
