"""End-to-end training, evaluation and artifact writing."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.base import clone

from .config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    DEFAULT_CV_FOLDS,
    DEFAULT_TEST_SIZE,
    DEFAULT_THRESHOLD,
    FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_FEATURES,
    RANDOM_STATE,
    REPORTS_DIR,
)
from .data import dataset_summary, load_cancer_data, split_data
from .evaluate import (
    evaluate_model,
    save_confusion_matrix,
    save_cv_comparison,
    save_roc_curve,
    save_threshold_analysis,
)
from .explain import (
    compute_permutation_importance,
    save_feature_importance,
    save_feature_importance_plot,
)
from .features import prepare_features
from .models import build_models, cross_validate_models, select_best_model
from .utils import save_json, timer


def train_pipeline(
    features=None,
    target=None,
    test_size: float = DEFAULT_TEST_SIZE,
    cv_folds: int = DEFAULT_CV_FOLDS,
    threshold: float = DEFAULT_THRESHOLD,
    random_state: int = RANDOM_STATE,
    artifacts_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
    run_importance: bool = True,
) -> dict:
    artifacts_path = Path(artifacts_dir or ARTIFACTS_DIR)
    reports_path = Path(reports_dir or REPORTS_DIR)
    artifacts_path.mkdir(parents=True, exist_ok=True)
    reports_path.mkdir(parents=True, exist_ok=True)

    if features is None or target is None:
        print("Loading Breast Cancer Wisconsin (Diagnostic) dataset...")
        features, target = load_cancer_data()
    target = target.astype(int)
    train_features, test_features, train_target, test_target = split_data(
        features, target, test_size=test_size, random_state=random_state
    )
    train_matrix = prepare_features(train_features)
    test_matrix = prepare_features(test_features)

    print(f"Training rows: {len(train_matrix):,}; test rows: {len(test_matrix):,}")
    models = build_models(random_state=random_state)
    with timer("Cross-validation"):
        scores = cross_validate_models(models, train_matrix, train_target, cv_folds, random_state)
    best_name = select_best_model(scores)
    print(f"Best model: {best_name} (ROC AUC {scores[best_name]['roc_auc']:.4f})")

    final_model = clone(models[best_name])
    with timer("Final fit"):
        final_model.fit(train_matrix, train_target)
    metrics = evaluate_model(final_model, test_matrix, test_target, threshold)
    trained_at = datetime.now(timezone.utc).isoformat()
    summary = dataset_summary(features, target)
    config = {
        "train_rows": len(train_matrix),
        "test_rows": len(test_matrix),
        "test_size": test_size,
        "cv_folds": cv_folds,
        "threshold": threshold,
        "random_state": random_state,
    }
    defaults = {column: float(value) for column, value in train_matrix.median().to_dict().items()}
    importance_rows = []
    if run_importance:
        with timer("Permutation importance"):
            importance = compute_permutation_importance(
                final_model, test_matrix, test_target, random_state=random_state
            )
        save_feature_importance(importance, reports_path / "feature_importance.csv")
        save_feature_importance_plot(importance, reports_path / "feature_importance.png")
        importance_rows = [
            {
                "feature": row["feature"],
                "importance_mean": round(float(row["importance_mean"]), 5),
                "importance_std": round(float(row["importance_std"]), 5),
            }
            for _, row in importance.head(10).iterrows()
        ]

    metadata = {
        "project": "breast-cancer-pipeline",
        "best_model": best_name,
        "trained_at": trained_at,
        "train_rows": len(train_matrix),
        "test_rows": len(test_matrix),
        "class_names": {int(key): value for key, value in CLASS_NAMES.items()},
        "metrics": metrics,
        "cv_scores": scores,
        "dataset_summary": summary,
        "config": config,
        "top_features": importance_rows,
    }
    artifact = {
        "model": final_model,
        "best_model": best_name,
        "trained_at": trained_at,
        "train_rows": len(train_matrix),
        "test_rows": len(test_matrix),
        "class_names": metadata["class_names"],
        "metrics": metrics,
        "threshold": threshold,
        "feature_columns": FEATURE_COLUMNS,
        "model_features": MODEL_FEATURES,
        "defaults": defaults,
        "top_features": importance_rows,
    }
    model_path = artifacts_path / "model.joblib"
    joblib.dump(artifact, model_path)
    save_json(metadata, artifacts_path / "metadata.json")
    if artifacts_path == ARTIFACTS_DIR:
        save_json(metadata, METADATA_PATH)
    save_json(metrics, reports_path / "metrics.json")
    save_json(scores, reports_path / "cv_results.json")
    save_confusion_matrix(metrics["confusion_matrix"], reports_path / "confusion_matrix.png")
    save_cv_comparison(scores, reports_path / "cv_comparison.png")
    save_threshold_analysis(metrics["threshold_analysis"], reports_path / "threshold_analysis.csv")
    probabilities = final_model.predict_proba(test_matrix)
    classes = [int(value) for value in final_model.classes_]
    malignant_probability = probabilities[:, classes.index(0)]
    save_roc_curve(test_target, malignant_probability, reports_path / "roc_curve.png")

    print(
        f"Test accuracy: {metrics['accuracy']:.4f} | ROC AUC: {metrics['roc_auc']:.4f}"
        f" | malignant recall: {metrics['recall_malignant']:.4f}"
    )
    print(f"Saved model to {model_path}")
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the breast cancer diagnostic model")
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--cv-folds", type=int, default=DEFAULT_CV_FOLDS)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--no-importance", action="store_true")
    args = parser.parse_args(argv)
    train_pipeline(
        test_size=args.test_size,
        cv_folds=args.cv_folds,
        threshold=args.threshold,
        run_importance=not args.no_importance,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
