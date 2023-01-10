import numpy as np
import pandas as pd

from metrics import ndcg_at_k, recall_at_k
from split import load_ratings, global_split

ratings = load_ratings()

# random split was leaking the future, use a time cutoff instead
# np.random.seed(0)
# mask = np.random.rand(len(ratings)) < 0.8
# train = ratings[mask]
# test = ratings[~mask]
CUTOFF = '2000-12-01'
train, test = global_split(ratings, CUTOFF)
print(len(train), len(test))

K = 10

# most popular = most ratings in train
pop = train.groupby('movie').size().sort_values(ascending=False)
print(list(pop.index[:K]))

seen = train.groupby('user').movie.apply(set)

# relevant = rated 4 or 5 in test
test_pos = test[test.rating >= 4]
# movies that only show up after the cutoff can't be recommended by anything,
# treat first rating date as "release" date and drop them
n = len(test_pos)
test_pos = test_pos[test_pos.movie.isin(train.movie.unique())]
print('dropped', n - len(test_pos), 'positives on new movies')
relevant = test_pos.groupby('user').movie.apply(set)
# only users we know something about
relevant = relevant[relevant.index.isin(train.user.unique())]
print('test users', len(relevant))

recalls, ndcgs = [], []
for user, rel in relevant.items():
    # dont recommend stuff they already rated
    top_k = [m for m in pop.index if m not in seen[user]][:K]
    recalls.append(recall_at_k(top_k, rel, K))
    ndcgs.append(ndcg_at_k(top_k, rel, K))

print('recall@10', np.mean(recalls))
print('ndcg@10', np.mean(ndcgs))
