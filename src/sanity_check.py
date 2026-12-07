from pathlib import Path
import pandas as pd


def run_sanity_check(data_dir: str = "data/ml-latest-small") -> None:
    base_path = Path(data_dir)
    ratings = pd.read_csv(base_path / "ratings.csv")
    movies = pd.read_csv(base_path / "movies.csv")

    print("=== RATINGS OVERVIEW ===")
    print(f"Rows: {len(ratings):,} | Columns: {list(ratings.columns)}")
    print("Missing values:\n", ratings.isna().sum())
    print(f"Unique users: {ratings['userId'].nunique():,}")
    print(f"Unique rated movies: {ratings['movieId'].nunique():,}")
    print(f"Rating scale: min={ratings['rating'].min()}, max={ratings['rating'].max()}")
    print("Rating value counts:\n", ratings["rating"].value_counts().sort_index())

    dates = pd.to_datetime(ratings["timestamp"], unit="s", utc=True)
    print(f"Date range (UTC): {dates.min()} -> {dates.max()}")

    print("\n=== MOVIES & GENRES OVERVIEW ===")
    print(f"Rows: {len(movies):,} | Columns: {list(movies.columns)}")
    print("Missing values:\n", movies.isna().sum())

    no_genre_count = (movies["genres"] == "(no genres listed)").sum()
    print(f"Movies with '(no genres listed)': {no_genre_count}")

    movies_parsed = movies.copy()
    movies_parsed["genre_list"] = movies_parsed["genres"].apply(
        lambda g: [] if g == "(no genres listed)" or pd.isna(g) else g.split("|")
    )
    all_genres = sorted({genre for genres in movies_parsed["genre_list"] for genre in genres})
    print(f"Distinct genres ({len(all_genres)}): {all_genres}")
    print(movies_parsed[["movieId", "title", "genre_list"]].head(5))


if __name__ == "__main__":
    run_sanity_check()