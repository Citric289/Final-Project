"""Select model features and one-hot encode categoricals."""
import pandas as pd

NUMERIC = ["Age", "Tenure", "Usage Frequency", "Support Calls", "Total Spend",
           "Last Interaction", "calc_delay", "last_payment_doy", "last_due_doy"]
CATEGORICAL = ["Gender", "Contract Length"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model feature matrix from a cleaned DataFrame.

    "Subscription Type" and the raw "Payment Delay" are not used (see README).
    """
    return pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, dtype=float)
