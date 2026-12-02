# Contributing

```bash
pip install -e ".[dev]"
ruff check src tests scripts
pytest
```

Add tests for new preprocessing, model or API behavior. Do not commit generated
artifacts, reports or raw data.
