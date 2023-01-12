import numpy as np
import scipy.sparse as sp

from .metrics import ndcg_at_k, recall_at_k


def build_matrix(train):
    user_ids = np.sort(train.user_id.unique())
    item_ids = np.sort(train.item_id.unique())
    u_idx = {u: i for i, u in enumerate(user_ids)}
    i_idx = {m: i for i, m in enumerate(item_ids)}
    rows = train.user_id.map(u_idx).values
    cols = train.item_id.map(i_idx).values
    X = sp.csr_matrix((np.ones(len(train)), (rows, cols)), shape=(len(user_ids), len(item_ids)))
    return X, user_ids, item_ids


def get_positives(test, user_ids, item_ids, threshold=4):
    """row -> set of columns the user liked in the test window.
    only known users and movies that were around before the cutoff"""
    u_idx = {u: i for i, u in enumerate(user_ids)}
    i_idx = {m: i for i, m in enumerate(item_ids)}
    pos = test[(test.rating >= threshold) & test.user_id.isin(u_idx) & test.item_id.isin(i_idx)]
    positives = {}
    for u, m in zip(pos.user_id, pos.item_id):
        positives.setdefault(u_idx[u], set()).add(i_idx[m])
    return positives


def evaluate(model, X, positives, k=10):
    rows = np.array(sorted(positives))
    scores = model.score(X, rows)
    scores[X[rows].toarray() > 0] = -np.inf
    top = np.argsort(-scores, axis=1)[:, :k]
    recall, ndcg = [], []
    for r, recs in zip(rows, top):
        recall.append(recall_at_k(list(recs), positives[r], k))
        ndcg.append(ndcg_at_k(list(recs), positives[r], k))
    return np.mean(recall), np.mean(ndcg)
