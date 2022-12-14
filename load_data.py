import pandas as pd

# ratings.dat format is UserID::MovieID::Rating::Timestamp
# need engine='python' for the :: separator otherwise pandas complains
ratings = pd.read_csv('data/ml-1m/ratings.dat', sep='::', names=['user', 'movie', 'rating', 'ts'], engine='python')
#ratings = pd.read_csv('data/ml-1m/ratings.dat', sep='::', header=None)
# movies.dat isnt utf8, some titles have accents
movies = pd.read_csv('data/ml-1m/movies.dat', sep='::', names=['movie', 'title', 'genres'], engine='python', encoding='latin-1')
#users = pd.read_csv('data/ml-1m/users.dat', sep='::')

print(ratings.head())
print(ratings.shape)
print(movies.head())

print('n users', ratings.user.nunique())
print('n movies', ratings.movie.nunique())
#print(ratings.rating.value_counts())
