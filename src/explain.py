"""Permutation feature importance for the selected model."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance


def compute_permutation_importance(
    model,
    features,
    target,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    result = permutation_importance(
        model,
        features,
        target,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    frame = pd.DataFrame(
        {
            "feature": features.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    return frame.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def save_feature_importance(frame: pd.DataFrame, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return output


def save_feature_importance_plot(frame: pd.DataFrame, path: str | Path, top_n: int = 15) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    top = frame.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["importance_mean"], color="#b14a2f", alpha=0.85)
    ax.set_xlabel("Mean ROC AUC drop")
    ax.set_title("Permutation importance on the holdout set")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output
