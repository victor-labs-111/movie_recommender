# ml1m-recs

Small movie recommender on MovieLens 1M. The question I wanted to answer:
**does a personalised ranker actually beat "just recommend what's popular"**,
especially for users with short histories, and what do we give up in
catalogue diversity when we chase accuracy?

Short answer: not by much, and not consistently. See [Results](#results).

## Setup

Python 3.10. Versions are pinned in `requirements.txt` (what I had installed
when running the final numbers).

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The dataset is not in the repo (the MovieLens licence doesn't allow
redistribution), see [data/README.md](data/README.md).

## Running

```bash
python run_eval.py --data-dir data/ml-1m --out results   # ~1-2 min, ALS is the slow part
python plot_tradeoff.py                                  # results/tradeoff.png
pytest
```

`python run_eval.py --models pop itemknn --no-tradeoff` is the quick version (~10 s).

## Setup of the experiment

Everything below was fixed before comparing models (constants at the top of
`run_eval.py`).

* **Split:** global time cutoffs T = 2000-11-01, 2000-12-01, 2001-01-01 (UTC).
  Train = everything rated before T, test = the 30 days after T.
  **Tie rule:** a rating with timestamp exactly T is a test rating
  (`train: t < T`, `test: T <= t < T+30d`).
  Random splits leak the future, which is how I first did it, numbers were way
  too optimistic.
* **Relevant:** test rating >= 4 stars. **K = 10.**
* **Eligible items:** movies whose first rating is before T (= appear in train).
  Rough proxy for "was in the catalogue". Positives on movies that only appear
  after T are dropped and counted.
* **Users evaluated:** at least one training rating and at least one positive on
  an eligible, *unseen* item. Users with no training ratings are cold starts:
  counted, not evaluated (nothing to personalise from).
* **Candidates:** the full eligible catalogue minus what the user already rated.
  Same candidates for every model, no sampled negatives. Ties broken by
  popularity then item id.
* **Metrics:** Recall@10, binary NDCG@10 (IDCG over min(#positives, 10)),
  averaged over evaluated users. Catalogue coverage = share of eligible movies
  appearing in at least one top-10 list.

Per-cutoff counts (cold starts, dropped positives, etc.) are written to
`results/split_manifest.json`.

## Models

| name | what |
| --- | --- |
| `pop` | number of training ratings per movie |
| `itemknn` | item-item cosine on the binary user x movie matrix, 100 neighbours, shrinkage 10 |
| `als` | implicit ALS (Hu et al. 2008), 64 factors, reg 0.1, alpha 10, 15 iterations, numpy only |

`itemknn` also has a `pop_penalty` β that divides scores by (count+1)^β, used
for the diversity sweep.

## Results

`results/metrics.csv`:

| cutoff | model | users | Recall@10 | NDCG@10 | coverage |
| --- | --- | ---: | ---: | ---: | ---: |
| 2000-11-01 | pop | 228 | 0.039 | **0.076** | 0.033 |
| | itemknn | 228 | **0.040** | 0.074 | 0.120 |
| | als | 228 | 0.037 | 0.054 | **0.234** |
| 2000-12-01 | pop | 522 | 0.047 | **0.131** | 0.034 |
| | itemknn | 522 | **0.051** | 0.105 | 0.169 |
| | als | 522 | **0.051** | 0.094 | **0.310** |
| 2001-01-01 | pop | 500 | 0.050 | **0.104** | 0.038 |
| | itemknn | 500 | **0.051** | 0.094 | 0.163 |
| | als | 500 | 0.046 | 0.073 | **0.310** |

* Recall is basically a tie. Popularity wins NDCG at every cutoff, i.e. when
  it gets a hit it gets it near the top.
* The personalised models cover roughly 3.5-9x more of the catalogue. Popularity
  recommends ~120 distinct movies to everyone.
* **Sparse histories** (`results/by_history.csv`): for users with 1-19 training
  ratings ItemKNN/ALS beat popularity on recall at the 2000-12-01 cutoff
  (0.075 / 0.091 vs 0.053) but lose at 2001-01-01 (0.034 / 0.037 vs 0.047).
  Only 26-39 users fall in that bucket, so I wouldn't read anything into
  either direction. Popularity has the best NDCG for this bucket at both cutoffs.
* **Cold starts dominate the test windows.** At the 2000-11-01 cutoff 2,106 of
  the 2,357 users who rate something in the test month have no history at all
  (ML-1M users joined in 2000 and rated in bursts). For them popularity is
  the only option we have anyway.

### Relevance vs diversity

![tradeoff](results/tradeoff.png)

Pushing β up trades recall for coverage until about β=0.5 (coverage
0.32-0.46, recall down to 1/5-1/3 of the β=0 value). Past that the ranking
collapses onto a handful of movies with one or two ratings, so coverage goes
*down* again and recall goes to zero. A small penalty (β≈0.25) roughly doubles coverage for ~30% less recall.

### Caveats

* Offline ratings ≠ what users would have clicked. A rating in the test window
  only tells us the user watched and rated it, not that they'd have liked
  our recommendation more than whatever they did watch. Popularity especially
  benefits because popular films are what people rate.
* "Eligible" is approximated by first rating date, not real release dates.
* Hyperparameters were not tuned on a separate validation window, just picked
  from common defaults. A properly tuned ALS might do better.
* No sampled-negative evaluation anywhere; all numbers rank the full catalogue.

## Layout

```
recsys/
  data.py       loading .dat files
  split.py      global temporal split + tie rule
  evaluate.py   eligibility, candidate set, ranking, per-bucket summaries
  metrics.py    recall / ndcg / coverage
  models.py     pop, itemknn, als
notebooks/      early exploration
run_eval.py     main experiment
plot_tradeoff.py
tests/
```

## References

* F. M. Harper, J. A. Konstan. The MovieLens Datasets: History and Context. ACM TiiS 5(4), 2015.
* Y. Hu, Y. Koren, C. Volinsky. Collaborative Filtering for Implicit Feedback Datasets. ICDM 2008.
* B. Sarwar et al. Item-based collaborative filtering recommendation algorithms. WWW 2001.
* M. F. Dacrema, P. Cremonesi, D. Jannach. Are we really making much progress? RecSys 2019.
