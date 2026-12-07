import pandas as pd


class PopularityRecommender:
    def __init__(self, top_k: int = 10) -> None:
        self.top_k = top_k
        self.ranked_movies: list[int] = []
        self.movie_popularity: dict[int, int] = {}
        self.user_seen_movies: dict[int, set[int]] = {}

    def fit(self, train_df: pd.DataFrame) -> "PopularityRecommender":
        # Popularity measured strictly on training interactions
        counts = (
            train_df.groupby("movieId")["rating"]
            .count()
            .sort_values(ascending=False)
        )
        self.ranked_movies = counts.index.tolist()
        self.movie_popularity = counts.to_dict()

        self.user_seen_movies = (
            train_df.groupby("userId")["movieId"]
            .apply(set)
            .to_dict()
        )
        return self

    def recommend(self, user_id: int) -> list[int]:
        seen = self.user_seen_movies.get(user_id, set())
        recs = [m for m in self.ranked_movies if m not in seen]
        return recs[: self.top_k]
