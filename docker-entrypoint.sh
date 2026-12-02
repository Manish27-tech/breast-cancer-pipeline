#!/bin/sh
set -eu

if [ ! -f artifacts/model.joblib ]; then
  echo "No model artifact found; training the diagnostic model."
  python -m src.train --cv-folds 3 --no-importance
fi

exec uvicorn src.api:app --host 0.0.0.0 --port 8000
