# Metrics

Training writes:

- `reports/metrics.json`
- `reports/cv_results.json`
- `reports/threshold_analysis.csv`
- `reports/confusion_matrix.png`
- `reports/roc_curve.png`
- `reports/cv_comparison.png`
- `reports/feature_importance.csv`
- `reports/feature_importance.png`

## Holdout metrics

- Accuracy
- Macro F1
- Malignant precision, recall and F1
- Balanced accuracy
- ROC AUC
- Brier score
- Log loss
- Confusion matrix
- Per-class support

## Threshold analysis

Precision, recall, F1 and predicted-positive count are reported across
thresholds from 0.10 to 0.90. Lower thresholds increase malignant recall at the
cost of more false positives. The default threshold is 0.50 and is configurable
at training and inference time.

## Selection metric

ROC AUC is used for model selection because it is threshold-independent and
reflects ranking quality across all operating points. Deployment teams should
choose a threshold based on the relative cost of false negatives and false
positives.
