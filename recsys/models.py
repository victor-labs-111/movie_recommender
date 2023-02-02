import numpy as np
import scipy.sparse as sp


class Popularity:
    def fit(self, X):
        self.counts = np.asarray(X.sum(axis=0)).ravel().astype(np.float32)
        return self

    def score(self, X, rows):
        return np.tile(self.counts, (len(rows), 1))


class ItemKNN:
    """item-item cosine on binary matrix, only keep the top `neighbours`
    most similar items for every item"""

    def __init__(self, neighbours=100, shrink=10.0):
        self.neighbours = neighbours
        self.shrink = shrink

    def fit(self, X):
        X = sp.csr_matrix(X, dtype=np.float32)
        n_items = X.shape[1]
        norms = np.sqrt(np.asarray(X.sum(axis=0)).ravel())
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
        return self

    def score(self, X, rows):
        return (X[rows] @ self.sim).toarray()


class ImplicitALS:
    """matrix factorisation for implicit feedback
    Hu, Koren, Volinsky 2008 "Collaborative filtering for implicit feedback datasets"

    p_ui = 1 if rated, c_ui = 1 + alpha * p_ui
    WIP
    """

    def __init__(self, factors=32, alpha=40, iterations=10):
        self.factors = factors
        self.alpha = alpha
        self.iterations = iterations

    def fit(self, X):
        n_users, n_items = X.shape
        self.U = np.random.normal(0, 0.01, (n_users, self.factors))
        self.V = np.random.normal(0, 0.01, (n_items, self.factors))
        P = X.toarray()
        C = 1 + self.alpha * P
        for it in range(self.iterations):
            for u in range(n_users):
                Cu = np.diag(C[u])
                A = self.V.T @ Cu @ self.V  # + reg * I ??
                b = self.V.T @ Cu @ P[u]
                self.U[u] = np.linalg.solve(A, b)
            for i in range(n_items):
                Ci = np.diag(C[:, i])
                A = self.U.T @ Ci @ self.U
                b = self.U.T @ Ci @ P[:, i]
                self.V[i] = np.linalg.solve(A, b)
            print('iter', it)
        return self

    def score(self, X, rows):
        return self.U[rows] @ self.V.T
