import pytest
from sklearn.model_selection import train_test_split

from src.data import load_cancer_data


@pytest.fixture(scope="session")
def cancer_data():
    return load_cancer_data()


@pytest.fixture()
def sample_data(cancer_data):
    features, target = cancer_data
    sampled_features, _, sampled_target, _ = train_test_split(
        features,
        target,
        train_size=240,
        stratify=target,
        random_state=42,
    )
    return sampled_features.reset_index(drop=True), sampled_target.reset_index(drop=True)
