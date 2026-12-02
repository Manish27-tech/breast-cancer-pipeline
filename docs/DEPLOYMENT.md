# Deployment

## Local

```bash
python -m pip install -e ".[dev]"
python -m src.train --cv-folds 5 --threshold 0.5
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

## Docker

```bash
docker compose up --build
```

The entrypoint trains the model if no artifact is present and then starts
Uvicorn. Mount `artifacts` to persist the fitted model across container
restarts.

## Production notes

- This demo is not a medical device and needs regulatory review before clinical use.
- Train and validate on local data, not only the public WDBC sample.
- Calibrate probabilities on a representative validation cohort.
- Select the threshold with clinical stakeholders using explicit cost trade-offs.
- Add authentication, audit logging, TLS and input provenance.
- Monitor drift, calibration, subgroup performance and override rates.
