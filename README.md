# Breast Cancer Diagnostic Pipeline

End-to-end **binary healthcare ML pipeline** built on the Breast Cancer Wisconsin
(Diagnostic) dataset. The project compares four classifiers, selects the best by
cross-validated ROC AUC, evaluates it on a held-out split, explains the model
with permutation importance, and serves calibrated risk estimates through
FastAPI and a browser interface.

> Educational and portfolio project only. It is not a medical device and must not
> be used for clinical decisions.

## Highlights

- 569 fine-needle aspirate samples, 30 clinical features
- 6 engineered clinical ratios
- Logistic regression, random forest, histogram gradient boosting and RBF SVM
- Stratified 5-fold cross-validation
- Best-model selection by ROC AUC
- Holdout accuracy, macro F1, malignant recall, precision, Brier score, ROC AUC
- Threshold analysis for malignant-risk triage
- Confusion matrix, ROC curve, CV comparison and permutation-importance plots
- Saved model + metadata + JSON/CSV/PNG reports
- FastAPI single and batch inference
- Browser risk dashboard with example profiles
- 20+ pytest tests, Ruff, GitHub Actions and Docker

## Quickstart

```bash
python -m pip install -e ".[dev]"
python -m src.train --cv-folds 5 --threshold 0.5
uvicorn src.api:app --reload
```

Open <http://127.0.0.1:8000>.

## Verified run

A stratified 455/114 train/holdout split with 5-fold CV selected logistic regression:

- **Best CV ROC AUC:** 0.9969
- **Holdout accuracy:** 0.9825
- **Holdout ROC AUC:** 0.9970
- **Malignant recall:** 0.9762
- **Malignant precision:** 0.9762
- **Brier score:** 0.0231

## Dataset

The pipeline uses scikit-learn's built-in copy of the UCI WDBC dataset. It
contains 212 malignant and 357 benign samples. Features are renamed to
snake_case and six ratios are engineered before modeling.

## Commands

```bash
python -m src.train --cv-folds 5 --threshold 0.5
python -m src.cli info
python -m src.cli predict --input example.json
python -m src.cli serve --port 8000
python -m pytest
ruff check src tests scripts
```

## Project layout

```text
src/        data, features, models, evaluation, training, inference, API
tests/      deterministic unit and integration tests
scripts/    dataset, pipeline and project checks
web/        browser risk dashboard
docs/       architecture, data card, model card, API and deployment guides
```

## Reports

Training writes:

- `artifacts/model.joblib`
- `artifacts/metadata.json`
- `reports/metrics.json`
- `reports/cv_results.json`
- `reports/threshold_analysis.csv`
- `reports/confusion_matrix.png`
- `reports/roc_curve.png`
- `reports/cv_comparison.png`
- `reports/feature_importance.csv`
- `reports/feature_importance.png`

## Docker

```bash
docker compose up --build
```

## License

MIT
