# Data Card

## Source

Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository, loaded
through scikit-learn's built-in `load_breast_cancer` copy.

## Size

- 569 samples
- 30 numeric features
- 2 classes
- 212 malignant
- 357 benign
- No missing values

## Features

Ten mean, ten standard-error and ten worst-value measurements describing cell
nuclei: radius, texture, perimeter, area, smoothness, compactness, concavity,
concave points, symmetry and fractal dimension.

## Target

`0` = malignant, `1` = benign. The pipeline reports the **malignant**
probability because that is the clinically interesting class.

## Intended use

Educational demonstration of healthcare ML engineering, model comparison and
risk communication. Not for diagnosis, treatment or triage.

## Risks

The dataset is small, historical and derived from a single clinical context.
Performance on different scanners, populations or staining protocols may be
substantially lower. Class labels are not a substitute for pathology review.
