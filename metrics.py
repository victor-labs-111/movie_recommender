import numpy as np


def recall_at_k(recs, relevant, k):
    hits = len(set(recs[:k]) & relevant)
    return hits / len(relevant)


def ndcg_at_k(recs, relevant, k):
    dcg = 0
    for i, item in enumerate(recs[:k]):
        if item in relevant:
            dcg += 1 / np.log2(i + 2)
    idcg = sum(1 / np.log2(i + 2) for i in range(k))
    return dcg / idcg
