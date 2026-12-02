# Architecture

```text
WDBC dataset
  -> snake_case schema + validation
  -> stratified train/test split
  -> 6 clinical ratio features
  -> 4-model stratified CV (ROC AUC)
  -> best model by ROC AUC
  -> holdout metrics + threshold analysis
  -> permutation importance
  -> model artifact, JSON/CSV/PNG reports
  -> FastAPI + browser dashboard
```

## Modules

- `src/data.py` — built-in dataset loading, renaming, splitting and summaries
- `src/features.py` — deterministic clinical ratios
- `src/models.py` — logistic regression, random forest, histogram gradient boosting and RBF SVM
- `src/train.py` — orchestration and artifact writing
- `src/evaluate.py` — metrics, ROC curve, confusion matrix and threshold analysis
- `src/explain.py` — permutation importance
- `src/predict.py` — partial-feature inference and threshold-based risk labels
- `src/api.py` — FastAPI service and static dashboard

## Leakage controls

The split happens before feature preparation. Cross-validation is stratified and
fits all preprocessing inside each fold. The holdout split is used only for the
final evaluation, permutation importance and report figures.
