"""Loading the MovieLens 1M files (ratings.dat / movies.dat).

The .dat files use '::' as separator, which pandas can only parse with the
python engine (slow-ish, ~5s for ratings, fine for us).
"""
import warnings
from pathlib import Path

import pandas as pd

RATING_COLS = ["user_id", "item_id", "rating", "timestamp"]


def _check(path):
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download ml-1m.zip from grouplens and unzip it "
            "into data/ (see data/README.md)"
        )


def load_ratings(data_dir="data/ml-1m"):
    path = Path(data_dir) / "ratings.dat"
    _check(path)
    df = pd.read_csv(
        path,
        sep="::",
        engine="python",
        names=RATING_COLS,
        dtype={"user_id": "int32", "item_id": "int32", "rating": "float32", "timestamp": "int64"},
    )
    # ML-1M is supposed to have one rating per (user, item) pair. Keep the latest
    # one if that's ever not true (e.g. someone points this at a different dump)
    dup = df.duplicated(["user_id", "item_id"], keep=False)
    if dup.any():
        warnings.warn(f"{int(dup.sum())} duplicated user/item rows, keeping the latest rating")
        df = (
            df.sort_values("timestamp", kind="mergesort")
            .drop_duplicates(["user_id", "item_id"], keep="last")
        )
    return df.reset_index(drop=True)


def load_movies(data_dir="data/ml-1m"):
    path = Path(data_dir) / "movies.dat"
    _check(path)
    # movies.dat is latin-1, utf-8 blows up on a few french titles
    movies = pd.read_csv(
        path, sep="::", engine="python", names=["item_id", "title", "genres"], encoding="latin-1"
    )
    return movies.set_index("item_id")
