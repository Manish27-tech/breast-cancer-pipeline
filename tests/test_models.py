from src.features import prepare_features
from src.models import build_models, cross_validate_models, select_best_model


def test_model_registry():
    assert set(build_models()) == {
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
        "svm_rbf",
    }


def test_cross_validation_and_selection(sample_data):
    features, target = sample_data
    scores = cross_validate_models(build_models(), prepare_features(features), target, cv_folds=2)
    assert set(scores) == set(build_models())
    for metrics in scores.values():
        assert 0 <= metrics["accuracy"] <= 1
        assert 0 <= metrics["macro_f1"] <= 1
        assert 0 <= metrics["roc_auc"] <= 1
    assert select_best_model(scores) in scores
