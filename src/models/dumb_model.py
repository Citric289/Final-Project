import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin


class DumbClassifier(BaseEstimator, ClassifierMixin):
    """Baseline: predict churn if support calls >= threshold.

    predict_proba gives the training churn rate on each side of the rule so we can plot an ROC curve.
    """

    def __init__(self, threshold: int = 5):
        self.threshold = threshold

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "DumbClassifier":
        """Get the churn rate for each side of the rule."""
        high = (X["Support Calls"] >= self.threshold).to_numpy()
        y = np.asarray(y)
        self.classes_ = np.array([0, 1])
        self.p_high_, self.p_low_ = y[high].mean(), y[~high].mean()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return [P(no churn), P(churn)] per row."""
        high = (X["Support Calls"] >= self.threshold).to_numpy()
        p1 = np.where(high, self.p_high_, self.p_low_)
        return np.column_stack([1 - p1, p1])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict 1 if support calls >= threshold, else 0."""
        return (X["Support Calls"] >= self.threshold).astype(int).to_numpy()


def train_dumb_model(X_train: pd.DataFrame, y_train: pd.Series) -> DumbClassifier:
    """Fit the baseline."""
    return DumbClassifier().fit(X_train, y_train)
