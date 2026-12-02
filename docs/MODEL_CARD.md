# Model Card

## Task

Binary classification of breast cell nuclei as malignant or benign.

## Candidates

- Logistic regression with standardization
- Random forest
- Histogram gradient boosting
- RBF support vector machine with probability estimates

## Selection

Stratified 5-fold cross-validation on the training split. The model with the
highest mean ROC AUC is refit on the full training split and evaluated once on
the holdout split.

## Output

- Threshold-based diagnosis label
- Malignant and benign probabilities
- Confidence
- Low/high risk band
- Global permutation importance

## Limitations

- Small, historical dataset from one clinical setting.
- Probability estimates may need recalibration for a new site.
- The default 0.5 threshold is not clinically validated.
- No external validation cohort.
- Not a medical device.
