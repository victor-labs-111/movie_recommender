"""Global temporal split, same cutoff T for every user.

Tie rule:
    train = ratings with t < T
    test  = ratings with T <= t < T + horizon
so a rating exactly at T goes to test.
"""
import pandas as pd


def temporal_split(ratings, cutoff, horizon_days=30):
    t0 = int(pd.Timestamp(cutoff, tz='UTC').timestamp())
    t1 = t0 + horizon_days * 24 * 3600
    train = ratings[ratings.timestamp < t0]
    test = ratings[(ratings.timestamp >= t0) & (ratings.timestamp < t1)]
    return train, test
