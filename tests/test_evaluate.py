import numpy as np
import pandas as pd
import pytest

from recsys.evaluate import build_eval_set, evaluate, history_bucket, popularity_order, rank_items
from recsys.models import ItemKNN, Popularity
from recsys.split import temporal_split, to_epoch

from .conftest import T


@pytest.fixture
def es(toy_ratings):
    return build_eval_set(temporal_split(toy_ratings, T, 30), threshold=4.0)


def cols(es, items):
    lookup = {int(i): c for c, i in enumerate(es.item_ids)}
    return {lookup[i] for i in items}


def test_eligible_items_are_train_items(es):
    assert list(es.item_ids) == [10, 11, 12, 13]  # 20 only appears after T


def test_counts(es):
    c = es.counts
    assert c["cold_start_users"] == 1  # user 3
    assert c["cold_start_test_ratings"] == 2
    assert c["positives_on_new_items"] == 1  # user 1 -> item 20
    assert c["eval_users"] == 2  # users 1 and 2
    assert c["known_test_users_without_eligible_positive"] == 1  # user 5


def test_positives(es):
    u1 = int(np.where(es.user_ids == 1)[0][0])
    u2 = int(np.where(es.user_ids == 2)[0][0])
    assert es.positives[u1] == cols(es, [13])
    assert es.positives[u2] == cols(es, [11])


def test_seen_items_never_recommended(es):
    model = Popularity().fit(es.X)
    lists, _ = rank_items(model.score(es.X, es.eval_rows), es.X, es.eval_rows, popularity_order(es.X), k=10)
    for row, lst in zip(es.eval_rows, lists):
        seen = set(es.X[row].indices)
        assert seen.isdisjoint(lst)
        # everything unseen is ranked when k > catalogue
        assert len(lst) == es.X.shape[1] - len(seen)


def test_seen_positive_is_dropped(toy_ratings):
    # user 1 re-rates item 10 (seen before T) inside the test window
    extra = toy_ratings.iloc[[0]].copy()
    extra["timestamp"] = to_epoch(T) + 5
    df = pd.concat([toy_ratings, extra], ignore_index=True)
    es2 = build_eval_set(temporal_split(df, T, 30))
    assert es2.counts["positives_already_seen"] == 1


def test_ties_broken_by_popularity(es):
    # all-zero scores -> pure popularity order
    rows = es.eval_rows
    zeros = np.zeros((len(rows), es.X.shape[1]))
    lists, _ = rank_items(zeros, es.X, rows, popularity_order(es.X), k=10)
    pop_lists, _ = rank_items(Popularity().fit(es.X).score(es.X, rows), es.X, rows, popularity_order(es.X), k=10)
    assert lists == pop_lists


def test_evaluate_runs(es):
    per_user, recs = evaluate(ItemKNN(neighbours=2, shrink=0).fit(es.X), es, k=2)
    assert len(per_user) == len(recs) == 2
    assert per_user["recall"].between(0, 1).all()


@pytest.mark.parametrize("n,label", [(1, "1-19"), (19, "1-19"), (20, "20-49"), (199, "50-199"), (200, "200+")])
def test_history_bucket(n, label):
    assert history_bucket(n) == label


def test_history_bucket_zero():
    with pytest.raises(ValueError):
        history_bucket(0)
