import pandas as pd

from src.data.load_data import load_dataset


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean one raw DataFrame (train or test) and add date-based columns.

    - "none" support calls -> 0 (numeric)
    - calc_delay: days between the due date and the payment date
    - last_payment_doy / last_due_doy: day of year of each date
    - "Customer Status" is dropped because it leaks the target
    No row-dependent statistics are used, so this is safe to run before splitting.
    """
    df = df.copy()
    df["Support Calls"] = pd.to_numeric(df["Support Calls"].replace("none", 0))
    due = pd.to_datetime("2024-" + df["Last Due Date"])
    paid = pd.to_datetime("2024-" + df["Last Payment Date"])
    df["calc_delay"] = (paid - due).dt.days
    df["last_payment_doy"] = paid.dt.dayofyear
    df["last_due_doy"] = due.dt.dayofyear
    return df.drop(columns=["Customer Status"], errors="ignore")


def fill_missing(X_train: pd.DataFrame, *others: pd.DataFrame) -> list[pd.DataFrame]:
    """Fill missing values with medians computed on X_train only (prevents leakage)."""
    medians = X_train.median()
    return [d.fillna(medians) for d in (X_train, *others)]


if __name__ == "__main__":
    cleaned = clean_dataset(load_dataset("data/raw/train.csv"))
    print(cleaned.head())
