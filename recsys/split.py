"""Global temporal split.

All users share the same cutoff time T (a "global" split, not per-user
leave-last-out), so nothing from the future can leak into training.

Tie rule (decided before picking cutoffs, see notes in README):
    train = ratings with timestamp <  T
    test  = ratings with T <= timestamp < T + horizon
so a rating stamped exactly at T belongs to the test window.
"""
from dataclasses import dataclass

import pandas as pd


@dataclass
class TemporalSplit:
    cutoff: pd.Timestamp
    horizon_days: int
    train: pd.DataFrame
    test: pd.DataFrame

    @property
    def test_end(self):
        return self.cutoff + pd.Timedelta(days=self.horizon_days)


def to_epoch(ts):
    """Timestamp/str -> unix seconds (UTC), same unit as ratings.dat"""
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return int(ts.timestamp())


def temporal_split(ratings, cutoff, horizon_days=30):
    if horizon_days <= 0:
        raise ValueError("horizon_days must be positive")
    t0 = to_epoch(cutoff)
    t1 = t0 + horizon_days * 24 * 3600
    ts = ratings["timestamp"]
    train = ratings[ts < t0]
    test = ratings[(ts >= t0) & (ts < t1)]
    if len(train) == 0:
        raise ValueError(f"cutoff {cutoff} is before the first rating, training set would be empty")
    return TemporalSplit(
        cutoff=pd.Timestamp(t0, unit="s", tz="UTC"),
        horizon_days=horizon_days,
        train=train.reset_index(drop=True),
        test=test.reset_index(drop=True),
    )
