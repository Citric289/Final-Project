from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_eda(df: pd.DataFrame, file_path: str) -> None:
    """Save bar charts of churn rate by Contract Length and by Support Calls."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    df.groupby("Contract Length")["Churn"].mean().plot.bar(
        ax=axes[0], title="Churn rate by contract length")
    df.groupby("Support Calls")["Churn"].mean().plot.bar(
        ax=axes[1], title="Churn rate by support calls")
    for ax in axes:
        ax.set_ylabel("Churn rate")
    fig.tight_layout()
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(file_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    from src.data.load_data import load_dataset
    from src.data.preprocess import clean_dataset

    plot_eda(clean_dataset(load_dataset("data/raw/train.csv")), "results/eda_churn_rates.png")
