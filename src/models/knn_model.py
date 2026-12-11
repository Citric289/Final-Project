import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.helper_functions import SEED

K_VALUES = (1, 5, 11, 21, 31, 51, 75, 101, 151, 201)


def train_knn_model(X_train: pd.DataFrame, y_train: pd.Series, k: int) -> Pipeline:
    """Fit k-NN on standardized features."""
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    return model.fit(X_train, y_train)


def assess_k_values(X_train: pd.DataFrame, y_train: pd.Series,
                    X_val: pd.DataFrame, y_val: pd.Series,
                    ks=K_VALUES, n_eval: int = 20000) -> dict:
    """Return {k: validation AUC}. Scored on a sample of n_eval validation rows so it runs faster."""
    sub = X_val.sample(n=min(n_eval, len(X_val)), random_state=SEED).index
    scores = {}
    for k in ks:
        probs = train_knn_model(X_train, y_train, k).predict_proba(X_val.loc[sub])[:, 1]
        scores[k] = roc_auc_score(y_val.loc[sub], probs)
    return scores
