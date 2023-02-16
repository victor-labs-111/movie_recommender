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
    """item-item cosine on binary matrix, only keep the top `neighbours`
    most similar items for every item

    pop_penalty (beta): scores are divided by (item_count + 1) ** beta, to push
    less popular movies up. beta = 0 is the normal model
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
        # shrink term so pairs with few co-ratings dont get sim ~1
        sim = co / (np.outer(norms, norms) + self.shrink + 1e-9)
        np.fill_diagonal(sim, 0.0)

        k = min(self.neighbours, n_items - 1)
        # for every target item (column) keep its k strongest neighbours
        drop = np.argpartition(-sim, k, axis=0)[k:, :]
        np.put_along_axis(sim, drop, 0.0, axis=0)
        # for j in range(n_items):
        #     order = np.argsort(-sim[:, j])
        #     sim[order[k:], j] = 0
        self.sim = sp.csr_matrix(sim.astype(np.float32))
        self.penalty = ((counts + 1.0) ** self.pop_penalty).astype(np.float32)
        return self

    def score(self, X, rows):
        s = (X[rows] @ self.sim).toarray()
        if self.pop_penalty:
            s = s / self.penalty
        return s


class ImplicitALS:
    """matrix factorisation for implicit feedback
    Hu, Koren, Volinsky 2008 "Collaborative filtering for implicit feedback datasets"

    p_ui = 1 if rated, c_ui = 1 + alpha * p_ui

    trick from the paper: Y^T C_u Y = Y^T Y + Y^T (C_u - I) Y and C_u - I is
    only nonzero for the items the user rated, so Y^T Y is computed once per
    sweep and the rest only touches the user's own items
    """

    name = "als"

    def __init__(self, factors=64, reg=0.1, alpha=10.0, iterations=15, seed=42):
        self.factors = factors
        self.reg = reg
        self.alpha = alpha
        self.iterations = iterations
        self.seed = seed

    def _solve(self, M, fixed):
        f = self.factors
        gram = fixed.T @ fixed
        out = np.zeros((M.shape[0], f))
        eye = self.reg * np.eye(f)
        for r in range(M.shape[0]):
            idx = M.indices[M.indptr[r]:M.indptr[r + 1]]
            if len(idx) == 0:
                continue
            Y = fixed[idx]
            A = gram + self.alpha * (Y.T @ Y) + eye
            b = (1.0 + self.alpha) * Y.sum(axis=0)
            out[r] = np.linalg.solve(A, b)
        return out

    def fit(self, X):
        X = sp.csr_matrix(X)
        # results were moving around by ~0.003 between runs, fix the seed
        rng = np.random.default_rng(self.seed)
        n_users, n_items = X.shape
        self.U = rng.normal(0, 0.01, (n_users, self.factors))
        self.V = rng.normal(0, 0.01, (n_items, self.factors))
        Xt = X.T.tocsr()
        for it in range(self.iterations):
            self.U = self._solve(X, self.V)
            self.V = self._solve(Xt, self.U)
            # print('iter', it)
        return self

    def score(self, X, rows):
        return self.U[rows] @ self.V.T


def make_model(name, **kw):
    models = {"pop": Popularity, "itemknn": ItemKNN, "als": ImplicitALS}
    return models[name](**kw)
