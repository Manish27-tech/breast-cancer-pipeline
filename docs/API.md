# API

## GET /api/health

Returns service status and whether the model artifact is loaded.

## GET /api/classes

Returns the malignant and benign labels.

## GET /api/examples

Returns two partial cytology profiles for the dashboard.

## GET /api/model

Returns the selected model, threshold, metrics, feature counts and top features.

## POST /api/predict

```json
{
  "features": {
    "mean_radius": 17.99,
    "mean_texture": 10.38,
    "mean_perimeter": 122.8,
    "mean_area": 1001.0
  },
  "threshold": 0.5
}
```

Response:

```json
{
  "label": 0,
  "label_name": "malignant",
  "confidence": 0.93,
  "malignant_probability": 0.93,
  "benign_probability": 0.07,
  "risk_level": "high",
  "threshold": 0.5,
  "probabilities": {"malignant": 0.93, "benign": 0.07}
}
```

Missing measurements are filled with training medians. Unknown feature names are
rejected with 422.

## POST /api/predict/batch

```json
{
  "rows": [
    {"mean_radius": 17.99},
    {"mean_radius": 12.45}
  ],
  "threshold": 0.5
}
```

The batch endpoint accepts 1–100 rows. The threshold must be strictly between 0
and 1.
