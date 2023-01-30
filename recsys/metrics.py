import numpy as np


def recall_at_k(recs, relevant, k):
    hits = len(set(recs[:k]) & relevant)
    return hits / len(relevant)


def ndcg_at_k(recs, relevant, k):
    dcg = 0
    for i, item in enumerate(recs[:k]):
        if item in relevant:
            dcg += 1 / np.log2(i + 2)
    # ideal ranking = all positives at the top, but there might be fewer than k of them
    # (was summing over all k positions before, made ndcg too low)
    n_ideal = min(len(relevant), k)
    idcg = sum(1 / np.log2(i + 2) for i in range(n_ideal))
    return dcg / idcg


def catalogue_coverage(rec_lists, n_catalogue):
    """fraction of the catalogue that is recommended to at least one user"""
    shown = set()
    for recs in rec_lists:
        shown.update(recs)
    return len(shown) / n_catalogue
