from src.metrics import (
    build_movie_genres,
    build_user_historical_genres,
    evaluate_recommendations,
)
from src.recommenders.popularity import PopularityRecommender
from src.splitter import load_ratings, temporal_train_val_test_split
import pandas as pd

ratings = load_ratings("data/ml-latest-small")
movies = pd.read_csv("data/ml-latest-small/movies.csv")

train_df, val_df, test_df = temporal_train_val_test_split(ratings)

movie_genres = build_movie_genres(movies)
hist_genres = build_user_historical_genres(train_df, movie_genres)

pop_model = PopularityRecommender(top_k=10).fit(train_df)
val_users = sorted(val_df["userId"].unique())
recs = {int(u): pop_model.recommend(int(u)) for u in val_users}

results = evaluate_recommendations(
    recommendations=recs,
    movie_to_genres=movie_genres,
    user_historical_genres=hist_genres,
    movie_popularity=pop_model.movie_popularity,
)
print(results)