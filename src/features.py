"""Clinical feature engineering."""

from __future__ import annotations

import pandas as pd

from .config import ENGINEERED_COLUMNS, FEATURE_COLUMNS, MODEL_FEATURES


def engineer_features(features: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(FEATURE_COLUMNS) - set(features.columns))
    if missing:
        raise ValueError(f"missing required features: {missing}")
    out = features.copy()
    out["area_radius_ratio"] = out["mean_area"] / (out["mean_radius"].pow(2) + 1e-9)
    out["perimeter_radius_ratio"] = out["mean_perimeter"] / (out["mean_radius"] + 1e-9)
    out["concavity_concave_ratio"] = out["mean_concavity"] / (out["mean_concave_points"] + 1e-9)
    out["worst_mean_radius_ratio"] = out["worst_radius"] / (out["mean_radius"] + 1e-9)
    out["worst_mean_texture_ratio"] = out["worst_texture"] / (out["mean_texture"] + 1e-9)
    out["compactness_smoothness_ratio"] = out["mean_compactness"] / (out["mean_smoothness"] + 1e-9)
    return out


def prepare_features(features: pd.DataFrame) -> pd.DataFrame:
    return engineer_features(features)[MODEL_FEATURES]


def feature_manifest() -> dict:
    return {
        "base_features": FEATURE_COLUMNS,
        "engineered_features": ENGINEERED_COLUMNS,
        "model_features": MODEL_FEATURES,
    }
