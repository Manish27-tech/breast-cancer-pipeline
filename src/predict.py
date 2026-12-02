"""Clinical risk inference wrapper."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from .config import CLASS_NAMES, DEFAULT_THRESHOLD, FEATURE_COLUMNS, MODEL_FEATURES, MODEL_PATH
from .features import prepare_features


class ModelNotFoundError(FileNotFoundError):
    pass


class CancerRiskPredictor:
    def __init__(self, artifact: dict):
        self.artifact = artifact
        self.model = artifact["model"]
        self.base_features = artifact.get("feature_columns", FEATURE_COLUMNS)
        self.model_features = artifact.get("model_features", MODEL_FEATURES)
        self.defaults = artifact.get("defaults", {})
        self.threshold = float(artifact.get("threshold", DEFAULT_THRESHOLD))
        self.class_names = {
            int(key): value for key, value in artifact.get("class_names", CLASS_NAMES).items()
        }

    @classmethod
    def load(cls, path: str | Path | None = None) -> CancerRiskPredictor:
        model_path = Path(path or MODEL_PATH)
        if not model_path.exists():
            raise ModelNotFoundError(
                f"Model artifact not found at {model_path}. Train it with: python -m src.train"
            )
        return cls(joblib.load(model_path))

    def info(self) -> dict:
        metrics = self.artifact.get("metrics", {})
        return {
            "best_model": self.artifact.get("best_model"),
            "trained_at": self.artifact.get("trained_at"),
            "train_rows": self.artifact.get("train_rows"),
            "test_rows": self.artifact.get("test_rows"),
            "threshold": self.threshold,
            "feature_count": len(self.base_features),
            "engineered_feature_count": len(self.model_features),
            "class_names": self.class_names,
            "top_features": self.artifact.get("top_features", []),
            "metrics": {
                key: metrics.get(key)
                for key in (
                    "accuracy",
                    "macro_f1",
                    "roc_auc",
                    "recall_malignant",
                    "precision_malignant",
                    "brier_score",
                )
                if key in metrics
            },
        }

    def _prepare(self, rows: list[dict]) -> pd.DataFrame:
        if not rows:
            raise ValueError("at least one feature row is required")
        prepared = []
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("each row must be an object of feature names to numbers")
            merged = {**self.defaults}
            for name, value in row.items():
                if name not in self.base_features:
                    raise ValueError(f"unknown feature: {name}")
                try:
                    merged[name] = float(value)
                except (TypeError, ValueError) as error:
                    raise ValueError(f"feature {name} must be numeric") from error
            prepared.append({name: merged.get(name, 0.0) for name in self.base_features})
        return prepare_features(pd.DataFrame(prepared))[self.model_features]

    def predict(self, rows: list[dict], threshold: float | None = None) -> list[dict]:
        frame = self._prepare(rows)
        probabilities = self.model.predict_proba(frame)
        classes = [int(value) for value in self.model.classes_]
        malignant_index = classes.index(0)
        cutoff = self.threshold if threshold is None else float(threshold)
        if not 0 < cutoff < 1:
            raise ValueError("threshold must be between 0 and 1")
        results = []
        for row_probabilities in probabilities:
            malignant = float(row_probabilities[malignant_index])
            label = 0 if malignant >= cutoff else 1
            results.append(
                {
                    "label": label,
                    "label_name": self.class_names.get(label, str(label)),
                    "confidence": round(malignant if label == 0 else 1 - malignant, 4),
                    "malignant_probability": round(malignant, 4),
                    "benign_probability": round(1 - malignant, 4),
                    "risk_level": "high" if malignant >= cutoff else "low",
                    "threshold": round(cutoff, 2),
                    "probabilities": {
                        "malignant": round(malignant, 4),
                        "benign": round(1 - malignant, 4),
                    },
                }
            )
        return results


def load_predictor(path: str | Path | None = None) -> CancerRiskPredictor:
    return CancerRiskPredictor.load(path)
