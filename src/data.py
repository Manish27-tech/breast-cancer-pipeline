"""Load and split the Breast Cancer Wisconsin (Diagnostic) dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from .config import (
    CLASS_NAMES,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    SKLEARN_COLUMN_MAP,
)


def load_cancer_data() -> tuple[pd.DataFrame, pd.Series]:
    """Return a snake_case feature frame and a binary target series."""
    dataset = load_breast_cancer(as_frame=True)
    frame = dataset.frame.copy()
    target = frame.pop("target").astype(int)
    target.name = "diagnosis"
    features = frame.rename(columns=SKLEARN_COLUMN_MAP)
    features = features[FEATURE_COLUMNS]
    return features, target


def split_data(
    features: pd.DataFrame,
    target: pd.Series,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        features,
        target,
        test_size=test_size,
        stratify=target,
        random_state=random_state,
    )


def dataset_summary(features: pd.DataFrame, target: pd.Series) -> dict:
    counts = target.value_counts().sort_index()
    return {
        "rows": len(features),
        "features": int(features.shape[1]),
        "classes": int(target.nunique()),
        "class_counts": [
            {
                "label": int(label),
                "name": CLASS_NAMES.get(int(label), str(label)),
                "rows": int(count),
            }
            for label, count in counts.items()
        ],
        "missing_values": int(features.isna().sum().sum()),
        "duplicate_rows": int(features.duplicated().sum()),
    }


def save_dataset(features: pd.DataFrame, target: pd.Series, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = features.copy()
    frame["diagnosis"] = target
    frame.to_csv(output, index=False)
    return output
