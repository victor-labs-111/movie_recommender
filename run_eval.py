"""Run the popularity vs personalised comparison on ML-1M.

    python run_eval.py --data-dir data/ml-1m --out results

Writes metrics.csv, by_history.csv, tradeoff.csv, split_manifest.json and
example_recs.txt into --out.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.data import load_movies, load_ratings
from recsys.evaluate import build_eval_set, evaluate, summarise, summarise_by_bucket
from recsys.models import make_model
from recsys.split import temporal_split

# frozen 2023-01-12, don't tune these on the test windows
K = 10
THRESHOLD = 4.0
CUTOFFS = ["2000-11-01", "2000-12-01", "2001-01-01"]
HORIZON_DAYS = 30

MODEL_PARAMS = {
    "pop": {},
    "itemknn": {"neighbours": 100, "shrink": 10.0},
    "als": {"factors": 64, "reg": 0.1, "alpha": 10.0, "iterations": 15, "seed": 42},
}
PENALTIES = [0.0, 0.25, 0.5, 0.75, 1.0]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data/ml-1m")
    p.add_argument("--out", default="results")
    p.add_argument("--cutoffs", nargs="+", default=CUTOFFS)
    p.add_argument("--horizon", type=int, default=HORIZON_DAYS)
    p.add_argument("--models", nargs="+", default=list(MODEL_PARAMS))
    p.add_argument("--no-tradeoff", action="store_true", help="skip the popularity penalty sweep")
    return p.parse_args()


def example_lists(es, recs, movies, n_users=3, seed=0):
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(es.eval_rows), size=min(n_users, len(es.eval_rows)), replace=False)
    lines = []
    for i in picks:
        row = es.eval_rows[i]
        uid = es.user_ids[row]
        hits = es.positives[int(row)]
        lines.append(f"user {uid} (history={es.history_len[row]}, positives={len(hits)})")
        for rank, col in enumerate(recs[i], 1):
            mark = "*" if col in hits else " "
            lines.append(f"  {rank:2d}{mark} {movies.loc[es.item_ids[col], 'title']}")
    return lines


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ratings = load_ratings(args.data_dir)
    movies = load_movies(args.data_dir)
    print(f"loaded {len(ratings):,} ratings")

    metrics, buckets, tradeoff, manifest, examples = [], [], [], [], []
    for cutoff in args.cutoffs:
        split = temporal_split(ratings, cutoff, args.horizon)
        es = build_eval_set(split, threshold=THRESHOLD)
        manifest.append(
            {
                "cutoff_utc": split.cutoff.isoformat(),
                "test_end_utc": split.test_end.isoformat(),
                "tie_rule": "train: t < cutoff; test: cutoff <= t < cutoff + horizon",
                "k": K,
                "positive_threshold": THRESHOLD,
                **es.counts,
            }
        )
        print(f"\ncutoff {cutoff}: {es.counts['eval_users']} users, {es.counts['eligible_items']} items")
        if len(es.eval_rows) == 0:
            print("  nobody to evaluate, skipping")
            continue
        pop_counts = np.asarray(es.X.sum(axis=0)).ravel()

        for name in args.models:
            t = time.time()
            model = make_model(name, **MODEL_PARAMS[name]).fit(es.X)
            per_user, recs = evaluate(model, es, k=K)
            row = summarise(per_user, recs, es.X.shape[1], pop_counts)
            metrics.append({"cutoff": cutoff, "model": name, **row})
            b = summarise_by_bucket(per_user, recs, es.X.shape[1])
            b.insert(0, "model", name)
            b.insert(0, "cutoff", cutoff)
            buckets.append(b)
            print(f"  {name:8s} recall@{K}={row['recall']:.4f} ndcg@{K}={row['ndcg']:.4f} "
                  f"cov={row['coverage']:.3f} ({time.time() - t:.0f}s)")
            if cutoff == args.cutoffs[-1]:
                examples += [f"== {name} @ {cutoff} =="] + example_lists(es, recs, movies) + [""]

        if not args.no_tradeoff:
            for beta in PENALTIES:
                model = make_model("itemknn", **MODEL_PARAMS["itemknn"], pop_penalty=beta).fit(es.X)
                per_user, recs = evaluate(model, es, k=K)
                row = summarise(per_user, recs, es.X.shape[1], pop_counts)
                tradeoff.append({"cutoff": cutoff, "pop_penalty": beta, **row})

    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False, float_format="%.4f")
    pd.concat(buckets).to_csv(out / "by_history.csv", index=False, float_format="%.4f")
    if tradeoff:
        pd.DataFrame(tradeoff).to_csv(out / "tradeoff.csv", index=False, float_format="%.4f")
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "example_recs.txt").write_text("\n".join(examples))
    print(f"\nwrote results to {out}/")


if __name__ == "__main__":
    main()
