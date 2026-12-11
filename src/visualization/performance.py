"""Validation metrics, confusion matrices, ROC curves, k-sweep plot."""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)


def plot_confusion_matrices(y_true: pd.Series, preds: dict, out_dir: Path) -> None:
    """Save one confusion matrix per model. `preds` is {model name: predictions}."""
    for name, pred in preds.items():
        ConfusionMatrixDisplay.from_predictions(y_true, pred)
        plt.title(f"Confusion matrix: {name}")
        slug = re.sub(r"\W+", "_", name).strip("_").lower()
        plt.savefig(out_dir / f"confusion_matrix_{slug}.png", dpi=150, bbox_inches="tight")
        plt.close()


def plot_performance_comparison(y_true: pd.Series, preds: dict, probs: dict,
                                out_dir: Path) -> pd.DataFrame:
    """Compute accuracy/precision/recall/specificity/F1/AUC for each model, save the
    table as CSV and a bar chart, and return the table."""
    rows = {}
    for name, pred in preds.items():
        tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
        rows[name] = {"accuracy": accuracy_score(y_true, pred),
                      "precision": precision_score(y_true, pred),
                      "recall": recall_score(y_true, pred),
                      "specificity": tn / (tn + fp),
                      "f1": f1_score(y_true, pred),
                      "auc": roc_auc_score(y_true, probs[name])}
    table = pd.DataFrame(rows).T.round(4)
    table.to_csv(out_dir / "validation_metrics.csv")
    table.T.plot.bar(figsize=(10, 5), title="Validation performance by model")
    plt.ylabel("Score")
    plt.xticks(rotation=0)
    plt.savefig(out_dir / "performance_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    return table


def plot_roc_curve(y_true: pd.Series, prob, label: str) -> float:
    """Add one ROC curve (labelled with its AUC) to the current figure; return the AUC."""
    fpr, tpr, _ = roc_curve(y_true, prob)
    auc = roc_auc_score(y_true, prob)
    plt.plot(fpr, tpr, label=f"{label} (AUC = {auc:.3f})")
    return auc


def save_roc_plot(path: Path) -> None:
    """Finish the current ROC figure (diagonal, labels, legend) and save it."""
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("Validation ROC curves")
    plt.legend()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_k_sweep(scores: dict, out_path: Path) -> None:
    """Plot validation AUC against k for k-NN."""
    plt.figure()
    plt.plot(list(scores), list(scores.values()), marker="o")
    plt.xlabel("k")
    plt.ylabel("Validation AUC")
    plt.title("k-NN: effect of k")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
