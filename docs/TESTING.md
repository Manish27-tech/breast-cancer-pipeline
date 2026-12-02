# Testing

```bash
python -m pytest
ruff check src tests scripts
python scripts/check_project.py
```

## Coverage

- Dataset schema, class counts, summaries and stratified splits
- Clinical ratio engineering and missing-feature validation
- Model registry, cross-validation and selection
- Holdout metrics, threshold analysis and per-class reporting
- Permutation importance and report files
- Partial-feature inference, threshold overrides and unknown features
- FastAPI health, classes, examples, prediction and batch endpoints
- CLI argument parsing
- JSON, seeding and formatting helpers
- A complete miniature training run

The tests use the built-in WDBC dataset and a deterministic 240-row stratified
sample. They do not require network access or a trained production artifact.
