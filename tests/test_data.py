from src.config import CLASS_NAMES, FEATURE_COLUMNS
from src.data import dataset_summary, split_data


def test_dataset_shape_and_schema(cancer_data):
    features, target = cancer_data
    assert features.shape == (569, 30)
    assert list(features.columns) == FEATURE_COLUMNS
    assert set(target.unique()) == {0, 1}
    assert target.value_counts().to_dict() == {1: 357, 0: 212}


def test_dataset_summary(cancer_data):
    features, target = cancer_data
    summary = dataset_summary(features, target)
    assert summary["rows"] == 569
    assert summary["features"] == 30
    assert summary["classes"] == 2
    assert summary["missing_values"] == 0
    assert {row["name"] for row in summary["class_counts"]} == set(CLASS_NAMES.values())


def test_stratified_split(cancer_data):
    features, target = cancer_data
    train_x, test_x, train_y, test_y = split_data(features, target, test_size=0.2, random_state=7)
    assert len(train_x) + len(test_x) == 569
    assert set(train_y.unique()) == {0, 1}
    assert set(test_y.unique()) == {0, 1}
