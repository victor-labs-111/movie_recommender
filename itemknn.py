import time

import numpy as np
import pandas as pd

ratings = pd.read_csv('data/ml-1m/ratings.dat', sep='::', names=['user', 'movie', 'rating', 'ts'], engine='python')

np.random.seed(0)
mask = np.random.rand(len(ratings)) < 0.8
train = ratings[mask]
test = ratings[~mask]

K = 10

# user x movie matrix, 1 if rated
t = time.time()
M = train.pivot_table(index='user', columns='movie', values='rating', aggfunc='count').fillna(0)
M = (M > 0).astype(float)
print('matrix', M.shape, time.time() - t)

# cosine similarity between movies
# sim[i,j] = dot(col i, col j) / (|col i| |col j|)
X = M.values
norms = np.sqrt((X ** 2).sum(axis=0))
#norms[norms == 0] = 1
sim = X.T @ X / np.outer(norms, norms)
np.fill_diagonal(sim, 0)
print('sim done', time.time() - t)

movie_ids = M.columns.values
user_ids = M.index.values

test_pos = test[test.rating >= 4]
relevant = test_pos.groupby('user').movie.apply(set)

recalls = []
# TODO all users, this is too slow
for n, (user, rel) in enumerate(relevant.items()):
    if n >= 200:
        break
    if user not in M.index:
        continue
    u = M.loc[user].values
    scores = np.zeros(len(movie_ids))
    for j in range(len(movie_ids)):
        scores[j] = np.dot(u, sim[:, j])
    # scores = u @ sim
    top = movie_ids[np.argsort(-scores)[:K]]
    hits = len(set(top) & rel)
    recalls.append(hits / K)

print('itemknn recall@10', np.mean(recalls), time.time() - t)
