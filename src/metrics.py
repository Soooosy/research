from collections import defaultdict
import numpy as np
import pandas as pd


def build_movie_genres(movies_df: pd.DataFrame) -> dict[int, set[str]]:
    movie_to_genres: dict[int, set[str]] = {}
    for _, row in movies_df.iterrows():
        raw = row.get("genres", "")
        if pd.isna(raw) or raw == "(no genres listed)" or raw == "":
            genres = set()
        else:
            genres = set(str(raw).split("|"))
        movie_to_genres[int(row["movieId"])] = genres
    return movie_to_genres


def build_user_historical_genres(
    train_df: pd.DataFrame,
    movie_to_genres: dict[int, set[str]],
    min_rating: float | None = None,
) -> dict[int, set[str]]:
    df = train_df if min_rating is None else train_df[train_df["rating"] >= min_rating]
    user_genres: dict[int, set[str]] = defaultdict(set)
    for _, row in df.iterrows():
        uid = int(row["userId"])
        mid = int(row["movieId"])
        user_genres[uid].update(movie_to_genres.get(mid, set()))
    return dict(user_genres)


def evaluate_recommendations(
    recommendations: dict[int, list[int]],
    movie_to_genres: dict[int, set[str]],
    user_historical_genres: dict[int, set[str]],
    movie_popularity: dict[int, int],
) -> dict[str, float]:
    """
    Computes:
      - avg_popularity: mean training rating count of recommended movies
      - avg_unique_genres_per_list: mean count of distinct genres in a user's top-K list
      - unseen_genre_rate: fraction of recommended movie-genre pairs that are NEW
        to that user compared to their historical training genres
    """
    pop_scores: list[float] = []
    unique_genre_counts: list[float] = []
    unseen_genre_ratios: list[float] = []

    for uid, rec_movies in recommendations.items():
        if not rec_movies:
            continue

        # 1. Popularity score (training interaction count)
        pops = [float(movie_popularity.get(mid, 0)) for mid in rec_movies]
        pop_scores.append(float(np.mean(pops)))

        # 2. Distinct genres in this user's recommended list
        list_genres: set[str] = set()
        hist_genres = user_historical_genres.get(uid, set())

        total_genre_slots = 0
        unseen_genre_slots = 0

        for mid in rec_movies:
            m_genres = movie_to_genres.get(mid, set())
            list_genres.update(m_genres)
            for g in m_genres:
                total_genre_slots += 1
                if g not in hist_genres:
                    unseen_genre_slots += 1

        unique_genre_counts.append(float(len(list_genres)))

        if total_genre_slots > 0:
            unseen_genre_ratios.append(unseen_genre_slots / total_genre_slots)

    return {
        "avg_popularity": float(np.mean(pop_scores)) if pop_scores else 0.0,
        "avg_unique_genres_per_list": (
            float(np.mean(unique_genre_counts)) if unique_genre_counts else 0.0
        ),
        "unseen_genre_rate": (
            float(np.mean(unseen_genre_ratios)) if unseen_genre_ratios else 0.0
        ),
    }