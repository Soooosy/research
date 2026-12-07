from pathlib import Path
import pandas as pd


def load_ratings(data_dir: str = "data/ml-latest-small") -> pd.DataFrame:
    ratings_path = Path(data_dir) / "ratings.csv"
    ratings = pd.read_csv(ratings_path)
    ratings["datetime"] = pd.to_datetime(ratings["timestamp"], unit="s", utc=True)
    return ratings


def temporal_train_val_test_split(
    ratings: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not (0 < train_ratio < 1) or not (0 < val_ratio < 1) or (train_ratio + val_ratio >= 1):
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1.0.")

    # Sort deterministically by timestamp, then userId and movieId for ties
    sorted_df = ratings.sort_values(
        by=["timestamp", "userId", "movieId"],
        kind="mergesort",
    ).reset_index(drop=True)

    n = len(sorted_df)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train_df = sorted_df.iloc[:train_end].copy()
    val_df = sorted_df.iloc[train_end:val_end].copy()
    test_df = sorted_df.iloc[val_end:].copy()

    assert_no_temporal_leakage(train_df, val_df, test_df)
    return train_df, val_df, test_df


def assert_no_temporal_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("One or more split partitions are empty.")

    if train_df["timestamp"].max() > val_df["timestamp"].min():
        raise AssertionError("Temporal leakage detected between train and validation sets.")

    if val_df["timestamp"].max() > test_df["timestamp"].min():
        raise AssertionError("Temporal leakage detected between validation and test sets.")


if __name__ == "__main__":
    df = load_ratings()
    train, val, test = temporal_train_val_test_split(df)
    print(f"Train: {len(train):,} rows | max ts={train['timestamp'].max()}")
    print(f"Val:   {len(val):,} rows | min ts={val['timestamp'].min()}, max ts={val['timestamp'].max()}")
    print(f"Test:  {len(test):,} rows | min ts={test['timestamp'].min()}, max ts={test['timestamp'].max()}")