import numpy as np


class Popularity:
    def fit(self, X):
        self.counts = np.asarray(X.sum(axis=0)).ravel()
        return self

    def score(self, X, rows):
        return np.tile(self.counts, (len(rows), 1))


class ItemKNN:
    """item-item cosine on binary matrix"""

    def fit(self, X):
        norms = np.sqrt(np.asarray(X.sum(axis=0)).ravel())
        co = (X.T @ X).toarray()
        self.sim = co / (np.outer(norms, norms) + 1e-9)
        np.fill_diagonal(self.sim, 0)
        return self

    def score(self, X, rows):
        return X[rows] @ self.sim
