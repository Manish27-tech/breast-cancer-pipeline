from src.train import train_pipeline


def test_train_pipeline_writes_artifacts(sample_data, tmp_path):
    features, target = sample_data
    metadata = train_pipeline(
        features=features,
        target=target,
        cv_folds=2,
        random_state=42,
        artifacts_dir=tmp_path / "artifacts",
        reports_dir=tmp_path / "reports",
        run_importance=False,
    )
    assert metadata["best_model"] in {
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
        "svm_rbf",
    }
    assert (tmp_path / "artifacts" / "model.joblib").exists()
    assert (tmp_path / "reports" / "metrics.json").exists()
    assert (tmp_path / "reports" / "cv_results.json").exists()
    assert (tmp_path / "reports" / "roc_curve.png").exists()
    assert metadata["train_rows"] + metadata["test_rows"] == 240
    assert 0 <= metadata["metrics"]["roc_auc"] <= 1
