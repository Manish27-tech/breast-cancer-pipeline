"""Validate the source tree and core imports."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api import create_app
from src.config import CLASS_NAMES
from src.features import feature_manifest

REQUIRED = ["src/train.py", "src/api.py", "web/index.html", "README.md"]


def main() -> None:
    missing = [path for path in REQUIRED if not (ROOT / path).exists()]
    if missing:
        raise SystemExit(f"missing files: {missing}")
    assert len(CLASS_NAMES) == 2
    assert len(feature_manifest()["model_features"]) == 36
    assert create_app().title == "Breast Cancer Risk API"
    print("Breast cancer project checks passed")


if __name__ == "__main__":
    main()
