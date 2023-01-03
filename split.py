import pandas as pd


def load_ratings(path='data/ml-1m/ratings.dat'):
    return pd.read_csv(path, sep='::', names=['user', 'movie', 'rating', 'ts'], engine='python')


def global_split(ratings, cutoff):
    """everything before cutoff is train, after is test. same date for all users"""
    t = pd.Timestamp(cutoff).timestamp()
    train = ratings[ratings.ts <= t]
    test = ratings[ratings.ts > t]
    return train, test
