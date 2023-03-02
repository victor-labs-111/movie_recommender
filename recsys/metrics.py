"""Ranking metrics. All binary relevance (a movie is relevant or it isn't).

ranked    : sequence of item ids, best first
positives : set of relevant item ids for that user
"""
import math


def recall_at_k(ranked, positives, k):
    if not positives:
        raise ValueError("recall is undefined for a user with no positives")
    hits = sum(1 for item in ranked[:k] if item in positives)
    return hits / len(positives)


def dcg_at_k(ranked, positives, k):
    # rank r (0-based) gets 1/log2(r+2), i.e. first position -> 1/log2(2) = 1
    return sum(1.0 / math.log2(r + 2) for r, item in enumerate(ranked[:k]) if item in positives)


def ndcg_at_k(ranked, positives, k):
    if not positives:
        raise ValueError("ndcg is undefined for a user with no positives")
    # ideal list puts all positives first, but only k slots are available
    n_ideal = min(len(positives), k)
    idcg = sum(1.0 / math.log2(r + 2) for r in range(n_ideal))
    return dcg_at_k(ranked, positives, k) / idcg


def catalogue_coverage(rec_lists, n_catalogue):
    """Fraction of the (eligible) catalogue that shows up in at least one top-K list."""
    if n_catalogue <= 0:
        return 0.0
    shown = set()
    for recs in rec_lists:
        shown.update(recs)
    return len(shown) / n_catalogue
