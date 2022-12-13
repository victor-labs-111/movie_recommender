import pandas as pd

# ratings.dat format is UserID::MovieID::Rating::Timestamp
ratings = pd.read_csv('data/ml-1m/ratings.dat', sep='::', names=['user', 'movie', 'rating', 'ts'])
#ratings = pd.read_csv('data/ml-1m/ratings.dat', sep='::', header=None)
movies = pd.read_csv('data/ml-1m/movies.dat', sep='::', names=['movie', 'title', 'genres'])
#users = pd.read_csv('data/ml-1m/users.dat', sep='::')

print(ratings.head())
print(ratings.shape)
print(movies.head())

print('n users', ratings.user.nunique())
print('n movies', ratings.movie.nunique())
#print(ratings.rating.value_counts())
