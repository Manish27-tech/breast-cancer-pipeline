"""Run the complete diagnostic pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train import train_pipeline


def main() -> None:
    metadata = train_pipeline(cv_folds=5, threshold=0.5)
    print(f"Best model: {metadata['best_model']}")
    print(f"ROC AUC: {metadata['metrics']['roc_auc']}")
    print("Serve with: uvicorn src.api:app --reload")


if __name__ == "__main__":
    main()
