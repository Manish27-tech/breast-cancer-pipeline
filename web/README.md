# Browser demo

FastAPI serves this folder at `/`. The dashboard:

- reads service and model metadata from `/api/health` and `/api/model`
- loads two cytology profiles from `/api/examples`
- submits measurements and a decision threshold to `/api/predict`
- renders malignant probability, risk band and global feature importance

The form sends the ten mean-nuclei measurements. The backend fills the remaining
twenty measurements and engineered ratios with training medians.
