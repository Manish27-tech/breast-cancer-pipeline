from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.explain import save_feature_importance, save_feature_importance_plot
from src.features import prepare_features


def test_permutation_importance_and_reports(sample_data, tmp_path):
    features, target = sample_data
    matrix = prepare_features(features)
    model = Pipeline(
        [("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]
    ).fit(matrix, target)
    from src.explain import compute_permutation_importance

    importance = compute_permutation_importance(model, matrix, target, n_repeats=3)
    assert len(importance) == 36
    assert importance.iloc[0]["importance_mean"] >= importance.iloc[-1]["importance_mean"]
    csv_path = save_feature_importance(importance, tmp_path / "importance.csv")
    plot_path = save_feature_importance_plot(importance, tmp_path / "importance.png")
    assert csv_path.exists()
    assert plot_path.exists()
