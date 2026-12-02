"""Project paths, feature schema and clinical labels."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"
DATA_DIR = ROOT_DIR / "data"
WEB_DIR = ROOT_DIR / "web"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

RANDOM_STATE = 42
DEFAULT_TEST_SIZE = 0.2
DEFAULT_CV_FOLDS = 5
DEFAULT_THRESHOLD = 0.5

CLASS_NAMES = {0: "malignant", 1: "benign"}
CLASS_LABELS = [0, 1]

FEATURE_COLUMNS = [
    "mean_radius",
    "mean_texture",
    "mean_perimeter",
    "mean_area",
    "mean_smoothness",
    "mean_compactness",
    "mean_concavity",
    "mean_concave_points",
    "mean_symmetry",
    "mean_fractal_dimension",
    "radius_error",
    "texture_error",
    "perimeter_error",
    "area_error",
    "smoothness_error",
    "compactness_error",
    "concavity_error",
    "concave_points_error",
    "symmetry_error",
    "fractal_dimension_error",
    "worst_radius",
    "worst_texture",
    "worst_perimeter",
    "worst_area",
    "worst_smoothness",
    "worst_compactness",
    "worst_concavity",
    "worst_concave_points",
    "worst_symmetry",
    "worst_fractal_dimension",
]

ENGINEERED_COLUMNS = [
    "area_radius_ratio",
    "perimeter_radius_ratio",
    "concavity_concave_ratio",
    "worst_mean_radius_ratio",
    "worst_mean_texture_ratio",
    "compactness_smoothness_ratio",
]

MODEL_FEATURES = FEATURE_COLUMNS + ENGINEERED_COLUMNS

SKLEARN_COLUMN_MAP = {
    "mean radius": "mean_radius",
    "mean texture": "mean_texture",
    "mean perimeter": "mean_perimeter",
    "mean area": "mean_area",
    "mean smoothness": "mean_smoothness",
    "mean compactness": "mean_compactness",
    "mean concavity": "mean_concavity",
    "mean concave points": "mean_concave_points",
    "mean symmetry": "mean_symmetry",
    "mean fractal dimension": "mean_fractal_dimension",
    "radius error": "radius_error",
    "texture error": "texture_error",
    "perimeter error": "perimeter_error",
    "area error": "area_error",
    "smoothness error": "smoothness_error",
    "compactness error": "compactness_error",
    "concavity error": "concavity_error",
    "concave points error": "concave_points_error",
    "symmetry error": "symmetry_error",
    "fractal dimension error": "fractal_dimension_error",
    "worst radius": "worst_radius",
    "worst texture": "worst_texture",
    "worst perimeter": "worst_perimeter",
    "worst area": "worst_area",
    "worst smoothness": "worst_smoothness",
    "worst compactness": "worst_compactness",
    "worst concavity": "worst_concavity",
    "worst concave points": "worst_concave_points",
    "worst symmetry": "worst_symmetry",
    "worst fractal dimension": "worst_fractal_dimension",
}
