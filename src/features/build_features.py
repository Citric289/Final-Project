"""Pick features and one-hot encode."""
import pandas as pd

NUMERIC = ["Age", "Tenure", "Usage Frequency", "Support Calls", "Total Spend",
           "Last Interaction", "calc_delay", "last_payment_doy", "last_due_doy"]
CATEGORICAL = ["Gender", "Contract Length"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the feature matrix from a cleaned DataFrame."""
    return pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, dtype=float)
