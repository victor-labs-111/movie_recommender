"""Recommenders. Every model works on the same thing:

    X : scipy.sparse csr matrix, users x eligible items, 1 = user rated the item
        before the cutoff (any star value, it's treated as implicit feedback)

fit(X) learns from it, score(rows) returns a dense (len(rows), n_items) array
where higher = better. Ranking / seen-item masking is done in evaluate.py so
all models get exactly the same treatment.
"""
import numpy as np
import scipy.sparse as sp


class Popularity:
    name = "pop"

    def fit(self, X):
        self.counts = np.asarray(X.sum(axis=0)).ravel().astype(np.float32)
        return self

    def score(self, X, rows):
        return np.tile(self.counts, (len(rows), 1))


class ItemKNN:
    """Item-item cosine similarity on the binary matrix, keeping the top
    `neighbours` most similar items per target item.

    pop_penalty (beta) divides scores by (item_count + 1) ** beta. beta=0 is the
    plain model, larger beta pushes less popular movies up (diversity knob).
    """

    name = "itemknn"

    def __init__(self, neighbours=100, shrink=10.0, pop_penalty=0.0):
        self.neighbours = neighbours
        self.shrink = shrink
        self.pop_penalty = pop_penalty

    def fit(self, X):
        X = sp.csr_matrix(X, dtype=np.float32)
        n_items = X.shape[1]
        counts = np.asarray(X.sum(axis=0)).ravel()
        norms = np.sqrt(counts)
        co = (X.T @ X).toarray()
        sim = co / (np.outer(norms, norms) + self.shrink + 1e-9)
        np.fill_diagonal(sim, 0.0)

        k = min(self.neighbours, n_items - 1)
        if 0 < k < n_items - 1:
            # for every target item (column) keep only its k strongest neighbours
            drop = np.argpartition(-sim, k, axis=0)[k:, :]
            np.put_along_axis(sim, drop, 0.0, axis=0)
        self.sim = sp.csr_matrix(sim.astype(np.float32))
        self.penalty = ((counts + 1.0) ** self.pop_penalty).astype(np.float32)
        return self

    def score(self, X, rows):
        s = (X[rows] @ self.sim).toarray()
        if self.pop_penalty:
            s = s / self.penalty
        return s


class ImplicitALS:
    """Weighted matrix factorisation for implicit feedback
    (Hu, Koren & Volinsky 2008), confidence c = 1 + alpha for observed pairs.

    Plain numpy, one small linear solve per user / item per sweep. Slow-ish
    but ML-1M is small enough (~1 min for 15 iterations on my laptop).
    """

    name = "als"

    def __init__(self, factors=64, reg=0.1, alpha=10.0, iterations=15, seed=42):
        self.factors = factors
        self.reg = reg
        self.alpha = alpha
        self.iterations = iterations
        self.seed = seed

    def _solve(self, M, fixed):
        # one ALS half-step: recompute all rows of M given the other side `fixed`
        f = self.factors
        gram = fixed.T @ fixed
        out = np.zeros((M.shape[0], f), dtype=np.float64)
        eye = self.reg * np.eye(f)
        for r in range(M.shape[0]):
            idx = M.indices[M.indptr[r] : M.indptr[r + 1]]
            if len(idx) == 0:
                continue  # no interactions -> stays zero vector
            Y = fixed[idx]
            A = gram + self.alpha * (Y.T @ Y) + eye
            b = (1.0 + self.alpha) * Y.sum(axis=0)
            out[r] = np.linalg.solve(A, b)
        return out

    def fit(self, X):
        X = sp.csr_matrix(X)
        rng = np.random.default_rng(self.seed)
        n_users, n_items = X.shape
        self.U = rng.normal(0, 0.01, (n_users, self.factors))
        self.V = rng.normal(0, 0.01, (n_items, self.factors))
        Xt = X.T.tocsr()
        for _ in range(self.iterations):
            self.U = self._solve(X, self.V)
            self.V = self._solve(Xt, self.U)
        return self

    def score(self, X, rows):
        return self.U[rows] @ self.V.T


def make_model(name, **kw):
    models = {"pop": Popularity, "itemknn": ItemKNN, "als": ImplicitALS}
    if name not in models:
        raise ValueError(f"unknown model {name!r}, pick one of {sorted(models)}")
    return models[name](**kw)
