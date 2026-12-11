from pathlib import Path

import pandas as pd


def load_dataset(file_path: str) -> pd.DataFrame:
    """Load a CSV file into a DataFrame."""
    return pd.read_csv(file_path)


def save_dataset(df: pd.DataFrame, file_path: str) -> None:
    """Save a DataFrame to CSV, creating the folder if needed."""
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(file_path, index=False)


if __name__ == "__main__":
    df = load_dataset("data/raw/train.csv")
    print(df.head())
