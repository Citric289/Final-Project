import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.helper_functions import SEED

K_VALUES = (1, 5, 11, 21, 31, 51, 75, 101, 151, 201)


def train_knn_model(X_train: pd.DataFrame, y_train: pd.Series, k: int) -> Pipeline:
    """Train a k-NN classifier on standardized features (scaling matters for distances)."""
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    return model.fit(X_train, y_train)


def assess_k_values(X_train: pd.DataFrame, y_train: pd.Series,
                    X_val: pd.DataFrame, y_val: pd.Series,
                    ks=K_VALUES, n_eval: int = 20000) -> dict:
    """Return {k: validation AUC} for each k.

    To keep the search fast, each k is scored on a fixed random subsample of
    `n_eval` validation rows; the chosen model is still evaluated on all of them.
    """
    sub = X_val.sample(n=min(n_eval, len(X_val)), random_state=SEED).index
    scores = {}
    for k in ks:
        probs = train_knn_model(X_train, y_train, k).predict_proba(X_val.loc[sub])[:, 1]
        scores[k] = roc_auc_score(y_val.loc[sub], probs)
    return scores
