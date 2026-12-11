from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save plots to results/ instead of opening windows
import matplotlib.pyplot as plt  # noqa: E402

from src.data.load_data import load_dataset, save_dataset
from src.data.preprocess import clean_dataset, fill_missing
from src.data.split_data import split_data
from src.features.build_features import build_features
from src.models.dumb_model import train_dumb_model
from src.models.knn_model import assess_k_values, train_knn_model
from src.models.train_model import make_submission, train_gb_model, train_tree_model
from src.utils.helper_functions import SEED, set_seed
from src.visualization.eda import plot_eda
from src.visualization.performance import (
    plot_confusion_matrices,
    plot_k_sweep,
    plot_performance_comparison,
    plot_roc_curve,
    save_roc_plot,
)

RESULTS = Path("results")
PROCESSED = Path("data/processed")


def main() -> None:
    set_seed(SEED)
    RESULTS.mkdir(exist_ok=True)

    print("---Loading data...")
    raw_train = load_dataset("data/raw/train.csv")
    raw_test = load_dataset("data/raw/test.csv")
    print(f"Raw train shape: {raw_train.shape}, raw test shape: {raw_test.shape}")

    print("---Cleaning data...")
    clean_train = clean_dataset(raw_train)
    clean_test = clean_dataset(raw_test)

    print("---Creating EDA visuals...")
    plot_eda(clean_train, RESULTS / "eda_churn_rates.png")

    print("---Building features and splitting data (70/30)...")
    X, y = build_features(clean_train), clean_train["Churn"]
    X_test = build_features(clean_test)
    X_train, X_val, y_train, y_val = split_data(X, y)
    X_train, X_val, X_test = fill_missing(X_train, X_val, X_test)
    save_dataset(X_train.assign(Churn=y_train), PROCESSED / "train_split.csv")
    save_dataset(X_val.assign(Churn=y_val), PROCESSED / "validation_split.csv")

    print("---Choosing k for k-NN...")
    k_scores = assess_k_values(X_train, y_train, X_val, y_val)
    best_k = max(k_scores, key=k_scores.get)
    plot_k_sweep(k_scores, RESULTS / "knn_k_sweep.png")
    print(f"Best k = {best_k} (validation AUC {k_scores[best_k]:.4f})")

    print("---Training models...")
    models = {
        "Baseline": train_dumb_model(X_train, y_train),
        f"{best_k}-NN": train_knn_model(X_train, y_train, best_k),
        "Decision Tree": train_tree_model(X_train, y_train),
        "Gradient Boosting": train_gb_model(X_train, y_train),
    }

    print("---Evaluating on validation set...")
    preds = {name: m.predict(X_val) for name, m in models.items()}
    probs = {name: m.predict_proba(X_val)[:, 1] for name, m in models.items()}

    plot_confusion_matrices(y_val, preds, RESULTS)
    table = plot_performance_comparison(y_val, preds, probs, RESULTS)
    print(table.to_string())

    plt.figure()
    for name in models:
        plot_roc_curve(y_val, probs[name], name)
    save_roc_plot(RESULTS / "roc_curves.png")

    best_label = table["auc"].idxmax()
    print(f"---Writing test submission (best model: {best_label})...")
    make_submission(models[best_label], X_train, y_train, X_val, y_val, X_test,
                    raw_test["CustomerID"], RESULTS / "submission.csv")

    print("Done.")


if __name__ == "__main__":
    main()
