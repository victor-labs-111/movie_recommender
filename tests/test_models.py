import numpy as np
import pytest
import scipy.sparse as sp

from recsys.models import ImplicitALS, ItemKNN, Popularity, make_model


@pytest.fixture
def X():
    # 4 users x 5 items, items 0/1 always together, item 4 never rated
    dense = np.array(
        [
            [1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0],
            [0, 0, 1, 1, 0],
            [1, 0, 0, 1, 0],
        ],
        dtype=np.float32,
    )
    return sp.csr_matrix(dense)


def test_popularity(X):
    s = Popularity().fit(X).score(X, np.array([0, 2]))
    assert s.shape == (2, 5)
    assert list(s[0]) == [3, 2, 2, 2, 0]


def test_itemknn_neighbour(X):
    m = ItemKNN(neighbours=4, shrink=0).fit(X)
    assert m.sim.diagonal().sum() == 0
    s = m.score(X, np.array([2]))[0]  # user 2 has items 2, 3
    # item 4 has no co-occurrences at all
    assert s[4] == 0


def test_itemknn_prunes(X):
    m = ItemKNN(neighbours=1, shrink=0).fit(X)
    nnz_per_col = np.diff(sp.csc_matrix(m.sim).indptr)
    assert (nnz_per_col <= 1).all()


def test_pop_penalty_lowers_popular_items(X):
    plain = ItemKNN(neighbours=4, shrink=0).fit(X).score(X, np.array([2]))[0]
    pen = ItemKNN(neighbours=4, shrink=0, pop_penalty=1.0).fit(X).score(X, np.array([2]))[0]
    assert pen[0] < plain[0]


def test_als_shapes_and_seed(X):
    a = ImplicitALS(factors=3, iterations=3, seed=1).fit(X)
    b = ImplicitALS(factors=3, iterations=3, seed=1).fit(X)
    assert a.score(X, np.array([0, 1])).shape == (2, 5)
    np.testing.assert_allclose(a.U, b.U)


def test_als_prefers_observed(X):
    m = ImplicitALS(factors=4, iterations=10, reg=0.01).fit(X)
    s = m.score(X, np.arange(4))
    # observed pairs should on average score higher than unobserved ones
    dense = X.toarray().astype(bool)
    assert s[dense].mean() > s[~dense].mean()


def test_make_model_unknown():
    with pytest.raises(ValueError):
        make_model("svd++")
