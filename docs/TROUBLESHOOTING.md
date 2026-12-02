# Troubleshooting

## API says the model is not trained

```bash
python -m src.train --cv-folds 5 --threshold 0.5
```

## Training is slower than expected

```bash
python -m src.train --cv-folds 2 --no-importance
```

## A feature name is rejected

Use the snake_case names from `src/config.py`, for example `mean_radius`,
`worst_texture` or `mean_concave_points`.

## Port 8000 is already in use

```bash
uvicorn src.api:app --port 8010
```

## Browser says the backend is unavailable

Open `http://127.0.0.1:8000` through Uvicorn. Opening `web/index.html` directly
will not provide the API endpoints.
