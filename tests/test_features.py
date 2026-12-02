import pytest

from src.config import ENGINEERED_COLUMNS, MODEL_FEATURES
from src.features import engineer_features, feature_manifest, prepare_features


def test_engineered_columns(sample_data):
    features, _ = sample_data
    result = engineer_features(features)
    assert set(ENGINEERED_COLUMNS).issubset(result.columns)
    assert (result["area_radius_ratio"] > 0).all()
    assert (result["worst_mean_radius_ratio"] > 0).all()


def test_prepare_features_schema(sample_data):
    features, _ = sample_data
    result = prepare_features(features)
    assert list(result.columns) == MODEL_FEATURES
    assert result.shape[0] == len(features)
    assert not result.isna().any().any()


def test_missing_feature_is_rejected(sample_data):
    features, _ = sample_data
    with pytest.raises(ValueError, match="missing required features"):
        engineer_features(features.drop(columns=["mean_radius"]))


def test_manifest():
    manifest = feature_manifest()
    assert len(manifest["base_features"]) == 30
    assert len(manifest["model_features"]) == 36
