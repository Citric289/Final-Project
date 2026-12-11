"""Decision tree and gradient boosting models, plus the final Kaggle submission."""
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier

from src.utils.helper_functions import SEED


def train_tree_model(X_train: pd.DataFrame, y_train: pd.Series) -> DecisionTreeClassifier:
    """Train a depth-limited decision tree."""
    model = DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, random_state=SEED)
    return model.fit(X_train, y_train)


def train_gb_model(X_train: pd.DataFrame, y_train: pd.Series) -> GradientBoostingClassifier:
    """Train the gradient boosting model (best model on the Kaggle leaderboard)."""
    model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.3,
                                       max_depth=3, random_state=SEED)
    return model.fit(X_train, y_train)


def make_submission(model, X_train: pd.DataFrame, y_train: pd.Series,
                    X_val: pd.DataFrame, y_val: pd.Series,
                    X_test: pd.DataFrame, ids: pd.Series, file_path: str) -> None:
    """Refit a fresh copy of `model` on train + validation, predict churn
    probabilities for the test set, and write the Kaggle submission CSV."""
    final = clone(model).fit(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))
    probs = final.predict_proba(X_test)[:, 1]
    pd.DataFrame({"CustomerID": ids, "Churn": probs}).to_csv(file_path, index=False)
