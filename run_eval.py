from recsys.data import load_ratings
from recsys.evaluate import build_matrix, evaluate, get_positives
from recsys.models import ItemKNN, Popularity
from recsys.split import temporal_split

# frozen 2023-01-12, don't tune these on the test windows
K = 10
THRESHOLD = 4.0
CUTOFF = '2000-12-01'
HORIZON_DAYS = 30

ratings = load_ratings()
train, test = temporal_split(ratings, CUTOFF, HORIZON_DAYS)
print(len(train), 'train', len(test), 'test')

X, user_ids, item_ids = build_matrix(train)
positives = get_positives(test, user_ids, item_ids, THRESHOLD)
print(len(positives), 'users to evaluate')

for name, model in [('pop', Popularity()), ('itemknn', ItemKNN())]:
    model.fit(X)
    r, n = evaluate(model, X, positives, K)
    print(f'{name:8s} recall@{K}={r:.4f} ndcg@{K}={n:.4f}')
