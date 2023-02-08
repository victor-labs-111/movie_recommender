import json
from pathlib import Path

from recsys.data import load_ratings
from recsys.evaluate import build_eval_set, evaluate, summarise, summarise_by_bucket
from recsys.models import ImplicitALS, ItemKNN, Popularity
from recsys.split import temporal_split

# frozen 2023-01-12, don't tune these on the test windows
K = 10
THRESHOLD = 4.0
CUTOFF = '2000-12-01'
HORIZON_DAYS = 30

out = Path('results')
out.mkdir(exist_ok=True)

ratings = load_ratings()
split = temporal_split(ratings, CUTOFF, HORIZON_DAYS)
es = build_eval_set(split, THRESHOLD)
for key, v in es.counts.items():
    print(f'{key:45s} {v}')

manifest = {'cutoff_utc': split.cutoff.isoformat(), 'test_end_utc': split.test_end.isoformat(),
            'k': K, 'positive_threshold': THRESHOLD, **es.counts}
(out / 'split_manifest.json').write_text(json.dumps(manifest, indent=2))

for name, model in [('pop', Popularity()), ('itemknn', ItemKNN()), ('als', ImplicitALS())]:
    model.fit(es.X)
    per_user, recs = evaluate(model, es, K)
    row = summarise(per_user, recs, es.X.shape[1])
    print(f'{name:8s} recall@{K}={row["recall"]:.4f} ndcg@{K}={row["ndcg"]:.4f} coverage={row["coverage"]:.3f}')
    print(summarise_by_bucket(per_user, recs, es.X.shape[1]).to_string(index=False))
