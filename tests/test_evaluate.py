from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluate import evaluate_model
from src.features import prepare_features


def test_holdout_metrics(sample_data):
    features, target = sample_data
    matrix = prepare_features(features)
    model = Pipeline(
        [("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]
    ).fit(matrix, target)
    metrics = evaluate_model(model, matrix, target, threshold=0.5)
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1
    assert 0 <= metrics["brier_score"] <= 1
    assert metrics["labels"] == [0, 1]
    assert len(metrics["confusion_matrix"]) == 2
    assert len(metrics["threshold_analysis"]) == 17
    assert len(metrics["per_class"]) == 2
