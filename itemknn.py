import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from metrics import ndcg_at_k, recall_at_k

from split import load_ratings, global_split

ratings = load_ratings()
train, test = global_split(ratings, '2000-12-01')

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
# movies that only show up after the cutoff can't be recommended by anything,
# treat first rating date as "release" date and drop them
n = len(test_pos)
test_pos = test_pos[test_pos.movie.isin(train.movie.unique())]
print('dropped', n - len(test_pos), 'positives on new movies')
relevant = test_pos.groupby('user').movie.apply(set)
relevant = relevant[relevant.index.isin(u_idx)]

eval_rows = np.array([u_idx[u] for u in relevant.index])
scores = X[eval_rows] @ sim   # all users at once!!
# already rated -> never recommend
scores[X[eval_rows].toarray() > 0] = -np.inf
top = np.argsort(-scores, axis=1)[:, :K]

recalls, ndcgs = [], []
for r, rel in zip(top, relevant.values):
    recs = list(movie_ids[r])
    recalls.append(recall_at_k(recs, rel, K))
    ndcgs.append(ndcg_at_k(recs, rel, K))

print('itemknn recall@10', np.mean(recalls), 'ndcg@10', np.mean(ndcgs), time.time() - t)
