"""Holdout metrics and report figures for the diagnostic model."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from .config import CLASS_NAMES


def _metrics_at_threshold(target, malignant_probability, threshold: float) -> dict:
    predicted = np.where(malignant_probability >= threshold, 0, 1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        target, predicted, labels=[0, 1], pos_label=0, average="binary", zero_division=0
    )
    return {
        "threshold": round(float(threshold), 2),
        "precision_malignant": round(float(precision), 4),
        "recall_malignant": round(float(recall), 4),
        "f1_malignant": round(float(f1), 4),
        "predicted_malignant": int(predicted.sum()),
    }


def evaluate_model(model, features, target, threshold: float = 0.5) -> dict:
    probabilities = model.predict_proba(features)
    classes = [int(value) for value in model.classes_]
    malignant_index = classes.index(0)
    malignant_probability = probabilities[:, malignant_index]
    predicted = np.where(malignant_probability >= threshold, 0, 1)
    precision, recall, f1, support = precision_recall_fscore_support(
        target, predicted, labels=[0, 1], zero_division=0
    )
    per_class = [
        {
            "label": int(label),
            "name": CLASS_NAMES.get(int(label), str(label)),
            "precision": round(float(precision[index]), 4),
            "recall": round(float(recall[index]), 4),
            "f1": round(float(f1[index]), 4),
            "support": int(support[index]),
        }
        for index, label in enumerate([0, 1])
    ]
    thresholds = [round(value, 2) for value in np.arange(0.1, 0.95, 0.05)]
    threshold_analysis = [
        _metrics_at_threshold(target, malignant_probability, value) for value in thresholds
    ]
    return {
        "accuracy": round(float(accuracy_score(target, predicted)), 4),
        "macro_f1": round(float(f1_score(target, predicted, average="macro", zero_division=0)), 4),
        "precision_malignant": round(float(precision[0]), 4),
        "recall_malignant": round(float(recall[0]), 4),
        "f1_malignant": round(float(f1[0]), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(target, predicted)), 4),
        "roc_auc": round(float(roc_auc_score(1 - target, malignant_probability)), 4),
        "brier_score": round(float(brier_score_loss(1 - target, malignant_probability)), 4),
        "log_loss": round(float(log_loss(target, probabilities, labels=[0, 1])), 4),
        "threshold": round(float(threshold), 2),
        "labels": [0, 1],
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(target, predicted, labels=[0, 1]).tolist(),
        "threshold_analysis": threshold_analysis,
    }


def save_confusion_matrix(matrix: list[list[int]], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    image = ax.imshow(values, cmap="Reds", aspect="auto")
    labels = ["Malignant", "Benign"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted diagnosis")
    ax.set_ylabel("Actual diagnosis")
    ax.set_title("Holdout confusion matrix")
    for row in range(2):
        for column in range(2):
            ax.text(column, row, str(values[row, column]), ha="center", va="center", color="#21130d")
    fig.colorbar(image, ax=ax, fraction=0.045, pad=0.04)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def save_roc_curve(target, malignant_probability, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    false_positive, true_positive, _ = roc_curve(1 - target, malignant_probability)
    auc = roc_auc_score(1 - target, malignant_probability)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.plot(false_positive, true_positive, color="#b14a2f", linewidth=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="#9b8d7b", linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Malignant-class ROC curve")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def save_cv_comparison(scores: dict[str, dict[str, float]], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    names = list(scores)
    metrics = ["accuracy", "macro_f1", "roc_auc"]
    colors = ["#3f8f72", "#d6a545", "#9b6a8f"]
    width = 0.24
    positions = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for offset, (metric, color) in enumerate(zip(metrics, colors, strict=True)):
        values = [scores[name][metric] for name in names]
        bars = ax.bar(positions + offset * width, values, width, label=metric.replace("_", " ").title(), color=color)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7)
    ax.set_xticks(positions + width, [name.replace("_", " ").title() for name in names])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Score")
    ax.set_title("Cross-validation model comparison")
    ax.legend(frameon=False, ncol=3, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def save_threshold_analysis(rows: list[dict], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    return output
