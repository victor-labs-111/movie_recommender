import pandas as pd


def load_ratings(data_dir='data/ml-1m'):
    return pd.read_csv(f'{data_dir}/ratings.dat', sep='::', engine='python',
                       names=['user_id', 'item_id', 'rating', 'timestamp'])


def load_movies(data_dir='data/ml-1m'):
    # latin-1 because of the accents in some titles
    movies = pd.read_csv(f'{data_dir}/movies.dat', sep='::', engine='python',
                         names=['item_id', 'title', 'genres'], encoding='latin-1')
    return movies.set_index('item_id')
