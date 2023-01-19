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
