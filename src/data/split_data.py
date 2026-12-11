import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.helper_functions import SEED


def split_data(X: pd.DataFrame, y: pd.Series, val_size: float = 0.3):
    """Split into 70% train / 30% validation (stratified, fixed seed).

    Returns X_train, X_val, y_train, y_val.
    """
    return train_test_split(X, y, test_size=val_size, random_state=SEED, stratify=y)
