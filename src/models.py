"""Clinical classifier candidates and cross-validation."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import RANDOM_STATE


def build_models(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        max_iter=2_000,
                        class_weight="balanced",
                        solver="liblinear",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=6,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=180,
                        learning_rate=0.05,
                        max_leaf_nodes=15,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "svm_rbf": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "clf",
                    SVC(
                        C=2.0,
                        gamma="scale",
                        probability=True,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def cross_validate_models(
    models: dict[str, Pipeline],
    features,
    target,
    cv_folds: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, dict[str, float]]:
    folds = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "macro_f1": "f1_macro",
        "roc_auc": "roc_auc",
        "balanced_accuracy": "balanced_accuracy",
    }
    results: dict[str, dict[str, float]] = {}
    for name, model in models.items():
        scores = cross_validate(model, features, target, cv=folds, scoring=scoring, n_jobs=1)
        results[name] = {
            key: round(float(np.mean(scores[f"test_{key}"])), 4)
            for key in scoring
        }
        results[name]["roc_auc_std"] = round(float(np.std(scores["test_roc_auc"])), 4)
        results[name]["fit_seconds"] = round(float(np.mean(scores["fit_time"])), 3)
    return results


def select_best_model(scores: dict[str, dict[str, float]], metric: str = "roc_auc") -> str:
    if not scores:
        raise ValueError("no cross-validation scores available")
    return max(scores, key=lambda name: scores[name][metric])
