import numpy as np
import pandas as pd

ratings = pd.read_csv('data/ml-1m/ratings.dat', sep='::', names=['user', 'movie', 'rating', 'ts'], engine='python')

# random 80/20 split for now
# TODO should this be per user?
np.random.seed(0)
mask = np.random.rand(len(ratings)) < 0.8
train = ratings[mask]
test = ratings[~mask]
print(len(train), len(test))

K = 10

# most popular = most ratings in train
pop = train.groupby('movie').size().sort_values(ascending=False)
top_k = list(pop.index[:K])
print(top_k)

# relevant = rated 4 or 5 in test
test_pos = test[test.rating >= 4]
relevant = test_pos.groupby('user').movie.apply(set)

recalls = []
for user, rel in relevant.items():
    hits = len(set(top_k) & rel)
    recalls.append(hits / K)
    # recalls.append(hits / len(rel))

print('recall@10', np.mean(recalls))
