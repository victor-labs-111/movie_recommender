"""Offline evaluation under a global time cutoff.

  * relevant = test rating >= threshold
  * eligible item = first rating before the cutoff (= shows up in train)
  * evaluated user = >= 1 train rating and >= 1 positive on an eligible item
    they hadn't rated before
  * all models rank the full eligible catalogue minus seen items, ties broken
    by popularity then item id
"""
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .metrics import catalogue_coverage, ndcg_at_k, recall_at_k

# training history length buckets, to see if personalisation helps sparse users
HISTORY_BINS = [(1, 19), (20, 49), (50, 199), (200, None)]


def history_bucket(n):
    for lo, hi in HISTORY_BINS:
        if n >= lo and (hi is None or n <= hi):
            return f"{lo}-{hi}" if hi is not None else f"{lo}+"


@dataclass
class EvalSet:
    X: sp.csr_matrix  # train users x eligible items
    user_ids: np.ndarray  # row -> raw user id
    item_ids: np.ndarray  # column -> raw item id
    eval_rows: np.ndarray  # rows of X that get evaluated
    positives: dict  # row -> set of columns
    history_len: np.ndarray  # number of train ratings per row
    counts: dict = field(default_factory=dict)


def build_eval_set(split, threshold=4.0):
    train, test = split.train, split.test

    item_ids = np.sort(train["item_id"].unique())
    user_ids = np.sort(train["user_id"].unique())
    item_col = pd.Series(np.arange(len(item_ids)), index=item_ids)
    user_row = pd.Series(np.arange(len(user_ids)), index=user_ids)

    X = sp.csr_matrix(
        (
            np.ones(len(train), dtype=np.float32),
            (user_row[train["user_id"]].values, item_col[train["item_id"]].values),
        ),
        shape=(len(user_ids), len(item_ids)),
    )
    history_len = np.diff(X.indptr)

    c = Counter()
    c["train_ratings"] = len(train)
    c["test_ratings"] = len(test)
    c["eligible_items"] = len(item_ids)
    test_users = test["user_id"].unique()
    c["test_users"] = len(test_users)

    # users with nothing before the cutoff -> cold start, can't personalise
    known = test["user_id"].isin(user_row.index)
    c["cold_start_users"] = int(pd.Series(test_users).isin(user_row.index).eq(False).sum())
    c["cold_start_test_ratings"] = int((~known).sum())

    pos = test[known & (test["rating"] >= threshold)]
    c["test_positives_known_users"] = len(pos)
    eligible = pos["item_id"].isin(item_col.index)
    c["positives_on_new_items"] = int((~eligible).sum())
    pos = pos[eligible]

    rows = user_row[pos["user_id"]].values
    cols = item_col[pos["item_id"]].values
    # shouldn't happen in ml-1m (one rating per pair) but check
    seen = np.asarray(X[rows, cols]).ravel() > 0
    c["positives_already_seen"] = int(seen.sum())
    rows, cols = rows[~seen], cols[~seen]

    positives = {}
    for r, col in zip(rows, cols):
        positives.setdefault(int(r), set()).add(int(col))
    eval_rows = np.array(sorted(positives), dtype=np.int64)

    c["eval_users"] = len(eval_rows)
    c["eval_positives"] = int(sum(len(v) for v in positives.values()))
    c["known_test_users_without_eligible_positive"] = int(
        test.loc[known, "user_id"].nunique() - len(eval_rows)
    )
    return EvalSet(X, user_ids, item_ids, eval_rows, positives, history_len, dict(c))


def popularity_order(X):
    counts = np.asarray(X.sum(axis=0)).ravel()
    cols = np.arange(X.shape[1])
    return np.lexsort((cols, -counts))  # last key is the primary one


def rank_items(scores, X, rows, pop_order, k):
    """top k columns per row with seen items removed.
    ties broken by popularity then item id (argsort is stable, so if the
    columns are already in popularity order ties keep that order)"""
    scores = np.array(scores, dtype=np.float64, copy=True)
    seen = X[rows]
    r_idx = np.repeat(np.arange(len(rows)), np.diff(seen.indptr))
    scores[r_idx, seen.indices] = -np.inf

    reordered = scores[:, pop_order]
    order = np.argsort(-reordered, axis=1, kind="stable")[:, :k]
    return pop_order[order]


def evaluate(model, es, k=10):
    pop_order = popularity_order(es.X)
    top = rank_items(model.score(es.X, es.eval_rows), es.X, es.eval_rows, pop_order, k)
    recall, ndcg = [], []
    for r, recs in zip(es.eval_rows, top):
        recall.append(recall_at_k(list(recs), es.positives[int(r)], k))
        ndcg.append(ndcg_at_k(list(recs), es.positives[int(r)], k))
    per_user = pd.DataFrame(
        {
            "user_id": es.user_ids[es.eval_rows],
            "history_len": es.history_len[es.eval_rows],
            "n_pos": [len(es.positives[int(r)]) for r in es.eval_rows],
            "recall": recall,
            "ndcg": ndcg,
        }
    )
    per_user["bucket"] = per_user["history_len"].map(history_bucket)
    return per_user, top


def summarise(per_user, recs, n_catalogue, pop_counts=None):
    row = {
        "users": len(per_user),
        "recall": per_user["recall"].mean(),
        "ndcg": per_user["ndcg"].mean(),
        "coverage": catalogue_coverage(recs, n_catalogue),
    }
    if pop_counts is not None:
        # mean popularity percentile of what we recommend (1.0 = most popular film)
        pct = pd.Series(pop_counts).rank(pct=True).values
        row["mean_pop_percentile"] = float(np.mean(pct[np.ravel(recs)]))
    return row


def summarise_by_bucket(per_user, recs, n_catalogue):
    rows = []
    labels = [history_bucket(lo) for lo, _ in HISTORY_BINS]  # keeps 50-199 before 200+
    for b in labels:
        mask = (per_user["bucket"] == b).values
        sub = per_user[mask]
        rows.append(
            {
                "bucket": b,
                "users": int(mask.sum()),
                "recall": sub["recall"].mean(),
                "ndcg": sub["ndcg"].mean(),
                "coverage": catalogue_coverage(recs[mask], n_catalogue),
            }
        )
    return pd.DataFrame(rows)
