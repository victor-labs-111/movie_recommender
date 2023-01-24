"""Global temporal split, same cutoff T for every user.

Tie rule:
    train = ratings with t < T
    test  = ratings with T <= t < T + horizon
so a rating exactly at T goes to test.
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


def temporal_split(ratings, cutoff, horizon_days=30):
    t0 = int(pd.Timestamp(cutoff, tz='UTC').timestamp())
    t1 = t0 + horizon_days * 24 * 3600
    train = ratings[ratings.timestamp < t0]
    test = ratings[(ratings.timestamp >= t0) & (ratings.timestamp < t1)]
    return TemporalSplit(pd.Timestamp(t0, unit='s', tz='UTC'), horizon_days,
                         train.reset_index(drop=True), test.reset_index(drop=True))
