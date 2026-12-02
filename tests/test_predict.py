import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import CLASS_NAMES, FEATURE_COLUMNS, MODEL_FEATURES
from src.features import prepare_features
from src.predict import CancerRiskPredictor


@pytest.fixture()
def predictor(sample_data):
    features, target = sample_data
    matrix = prepare_features(features)
    model = Pipeline(
        [("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]
    ).fit(matrix, target)
    return CancerRiskPredictor(
        {
            "model": model,
            "best_model": "test",
            "feature_columns": FEATURE_COLUMNS,
            "model_features": MODEL_FEATURES,
            "defaults": {column: float(value) for column, value in matrix.median().to_dict().items()},
            "class_names": CLASS_NAMES,
            "threshold": 0.5,
            "metrics": {"accuracy": 0.9, "roc_auc": 0.95},
            "top_features": [],
        }
    )


def test_predict_partial_features(predictor):
    result = predictor.predict([{"mean_radius": 17.99, "mean_texture": 10.38}])[0]
    assert result["label"] in {0, 1}
    assert result["label_name"] == CLASS_NAMES[result["label"]]
    assert abs(result["malignant_probability"] + result["benign_probability"] - 1) < 1e-3
    assert result["risk_level"] in {"low", "high"}


def test_threshold_override():
    class FixedModel:
        classes_ = np.asarray([0, 1])

        def predict_proba(self, frame):
            return np.tile(np.asarray([0.8, 0.2]), (len(frame), 1))

    predictor = CancerRiskPredictor(
        {
            "model": FixedModel(),
            "feature_columns": FEATURE_COLUMNS,
            "model_features": MODEL_FEATURES,
            "defaults": {column: 0.0 for column in MODEL_FEATURES},
            "class_names": CLASS_NAMES,
            "threshold": 0.5,
        }
    )
    low = predictor.predict([{}], threshold=0.9)[0]
    high = predictor.predict([{}], threshold=0.5)[0]
    assert low["malignant_probability"] == high["malignant_probability"] == 0.8
    assert low["label"] == 1
    assert high["label"] == 0


def test_unknown_feature_is_rejected(predictor):
    with pytest.raises(ValueError, match="unknown feature"):
        predictor.predict([{"not_a_feature": 1.0}])


def test_info(predictor):
    info = predictor.info()
    assert info["feature_count"] == 30
    assert info["engineered_feature_count"] == 36
    assert info["metrics"]["roc_auc"] == 0.95
