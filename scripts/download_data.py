"""Export the built-in WDBC dataset to CSV."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_DIR
from src.data import load_cancer_data, save_dataset


def main() -> None:
    features, target = load_cancer_data()
    output = DATA_DIR / "breast_cancer_wdbc.csv"
    save_dataset(features, target, output)
    print(f"Saved {len(features):,} rows to {output}")


if __name__ == "__main__":
    main()
