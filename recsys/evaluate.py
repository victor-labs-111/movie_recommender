"""Offline evaluation under a global time cutoff.

Protocol (frozen before looking at any model numbers):
  * relevant ("positive") = test rating >= threshold (4 stars by default)
  * an item is eligible if its first rating is before the cutoff, i.e. it
    appears in the training data. This is our approximation of "the movie was
    available in the catalogue at time T".
  * a user is evaluated if they have >= 1 training rating and >= 1 positive on
    an eligible item they had NOT already rated before the cutoff
  * every model ranks the complete eligible catalogue minus the user's seen
    items (same candidate set for every model, no negative sampling)
  * ties are broken by training popularity, then item id
"""
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .metrics import catalogue_coverage, ndcg_at_k, recall_at_k

HISTORY_BINS = [(1, 19), (20, 49), (50, 199), (200, None)]


def history_bucket(n):
    for lo, hi in HISTORY_BINS:
        if n >= lo and (hi is None or n <= hi):
            return f"{lo}-{hi}" if hi is not None else f"{lo}+"
    raise ValueError(f"history length {n} not covered")  # n == 0 is a cold start


@dataclass
class EvalSet:
    X: sp.csr_matrix  # train users x eligible items
    user_ids: np.ndarray  # row -> raw user id
    item_ids: np.ndarray  # column -> raw item id
    eval_rows: np.ndarray  # rows of X that get evaluated
    positives: dict  # row -> set of column indices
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
    X.data[:] = 1.0  # in case a pair appears twice
    history_len = np.diff(X.indptr)

    c = Counter()
    c["train_ratings"] = len(train)
    c["test_ratings"] = len(test)
    c["eligible_items"] = len(item_ids)
    test_users = test["user_id"].unique()
    c["test_users"] = len(test_users)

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


def rank_items(scores, X, rows, pop_order, k):
    """Top-k columns per row, seen items removed, ties -> popularity -> item id.

    pop_order is a permutation of columns from most to least popular, with
    item id as secondary key. Sorting a stable argsort in that column order
    gives us the tie-breaking for free.
    """
    scores = np.array(scores, dtype=np.float64, copy=True)
    seen = X[rows]
    r_idx = np.repeat(np.arange(len(rows)), np.diff(seen.indptr))
    scores[r_idx, seen.indices] = -np.inf

    reordered = scores[:, pop_order]
    order = np.argsort(-reordered, axis=1, kind="stable")[:, :k]
    top = pop_order[order]
    top_scores = np.take_along_axis(scores, top, axis=1)

    out = []
    for r in range(len(rows)):
        valid = np.isfinite(top_scores[r])  # user has < k unseen eligible items
        out.append(top[r][valid].tolist())
    return out, top_scores


def popularity_order(X):
    counts = np.asarray(X.sum(axis=0)).ravel()
    cols = np.arange(X.shape[1])
    return np.lexsort((cols, -counts))  # last key is the primary one


def evaluate(model, es, k=10, batch=1024):
    """Returns (per_user DataFrame, rec lists)"""
    pop_order = popularity_order(es.X)
    recs, recall, ndcg, zero_filled = [], [], [], []
    for start in range(0, len(es.eval_rows), batch):
        rows = es.eval_rows[start : start + batch]
        scores = model.score(es.X, rows)
        lists, top_scores = rank_items(scores, es.X, rows, pop_order, k)
        for r, lst, ts in zip(rows, lists, top_scores):
            pos = es.positives[int(r)]
            recs.append(lst)
            recall.append(recall_at_k(lst, pos, k))
            ndcg.append(ndcg_at_k(lst, pos, k))
            # how many slots were only filled because of the popularity tie-break
            zero_filled.append(int(np.sum(ts[: len(lst)] == 0)))

    per_user = pd.DataFrame(
        {
            "user_id": es.user_ids[es.eval_rows],
            "history_len": es.history_len[es.eval_rows],
            "n_pos": [len(es.positives[int(r)]) for r in es.eval_rows],
            "recall": recall,
            "ndcg": ndcg,
            "zero_score_slots": zero_filled,
        }
    )
    per_user["bucket"] = per_user["history_len"].map(history_bucket)
    return per_user, recs


def summarise(per_user, recs, n_catalogue, pop_counts=None):
    row = {
        "users": len(per_user),
        "recall": per_user["recall"].mean(),
        "ndcg": per_user["ndcg"].mean(),
        "coverage": catalogue_coverage(recs, n_catalogue),
        "users_with_zero_score_slots": int((per_user["zero_score_slots"] > 0).sum()),
    }
    if pop_counts is not None and len(recs):
        # mean popularity percentile of what we recommend (1.0 = most popular film)
        pct = pd.Series(pop_counts).rank(pct=True).values
        flat = [i for lst in recs for i in lst]
        row["mean_pop_percentile"] = float(np.mean(pct[flat])) if flat else float("nan")
    return row


def summarise_by_bucket(per_user, recs, n_catalogue):
    rows = []
    labels = [history_bucket(lo) for lo, _ in HISTORY_BINS]
    arr = np.empty(len(recs), dtype=object)  # ragged lists, np.array() would try to stack them
    arr[:] = recs
    recs = arr
    for b in labels:
        mask = (per_user["bucket"] == b).values
        if not mask.any():
            rows.append({"bucket": b, "users": 0})
            continue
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
