import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

ratings = pd.read_csv('data/ml-1m/ratings.dat', sep='::', names=['user', 'movie', 'rating', 'ts'], engine='python')

np.random.seed(0)
mask = np.random.rand(len(ratings)) < 0.8
train = ratings[mask]
test = ratings[~mask]

K = 10

t = time.time()
# map ids to rows/cols
user_ids = np.sort(train.user.unique())
movie_ids = np.sort(train.movie.unique())
u_idx = {u: i for i, u in enumerate(user_ids)}
m_idx = {m: i for i, m in enumerate(movie_ids)}

rows = train.user.map(u_idx).values
cols = train.movie.map(m_idx).values
X = sp.csr_matrix((np.ones(len(train)), (rows, cols)), shape=(len(user_ids), len(movie_ids)))
print('matrix', X.shape, X.nnz, time.time() - t)

# cosine
norms = np.sqrt(np.asarray(X.sum(axis=0)).ravel())  # binary so sum of squares = sum
co = (X.T @ X).toarray()
sim = co / (np.outer(norms, norms) + 1e-9)
np.fill_diagonal(sim, 0)
print('sim done', time.time() - t)

test_pos = test[test.rating >= 4]
relevant = test_pos.groupby('user').movie.apply(set)
relevant = relevant[relevant.index.isin(u_idx)]

eval_rows = np.array([u_idx[u] for u in relevant.index])
scores = X[eval_rows] @ sim   # all users at once!!
top = np.argsort(-scores, axis=1)[:, :K]

recalls = []
for r, rel in zip(top, relevant.values):
    recs = set(movie_ids[r])
    hits = len(recs & rel)
    recalls.append(hits / K)

print('itemknn recall@10', np.mean(recalls), time.time() - t)
