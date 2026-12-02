"""FastAPI diagnostic risk service."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import CLASS_NAMES, WEB_DIR
from .predict import ModelNotFoundError, load_predictor
from .schemas import BatchPredictionRequest, PredictionRequest, PredictionResponse

EXAMPLES = [
    {
        "name": "Higher-risk profile",
        "features": {
            "mean_radius": 27.42,
            "mean_texture": 26.27,
            "mean_perimeter": 186.9,
            "mean_area": 2501.0,
            "mean_smoothness": 0.1084,
            "mean_compactness": 0.1988,
            "mean_concavity": 0.3635,
            "mean_concave_points": 0.1689,
            "mean_symmetry": 0.2061,
            "mean_fractal_dimension": 0.05623,
            "radius_error": 2.547,
            "texture_error": 1.306,
            "perimeter_error": 18.65,
            "area_error": 542.2,
            "smoothness_error": 0.00765,
            "compactness_error": 0.05374,
            "concavity_error": 0.08055,
            "concave_points_error": 0.02598,
            "symmetry_error": 0.01697,
            "fractal_dimension_error": 0.004558,
            "worst_radius": 36.04,
            "worst_texture": 31.37,
            "worst_perimeter": 251.2,
            "worst_area": 4254.0,
            "worst_smoothness": 0.1357,
            "worst_compactness": 0.4256,
            "worst_concavity": 0.6833,
            "worst_concave_points": 0.2625,
            "worst_symmetry": 0.2641,
            "worst_fractal_dimension": 0.07427,
        },
    },
    {
        "name": "Lower-risk profile",
        "features": {
            "mean_radius": 9.397,
            "mean_texture": 21.68,
            "mean_perimeter": 59.75,
            "mean_area": 268.8,
            "mean_smoothness": 0.07969,
            "mean_compactness": 0.06053,
            "mean_concavity": 0.03735,
            "mean_concave_points": 0.005128,
            "mean_symmetry": 0.1274,
            "mean_fractal_dimension": 0.06724,
            "radius_error": 0.1186,
            "texture_error": 1.182,
            "perimeter_error": 1.174,
            "area_error": 6.802,
            "smoothness_error": 0.005515,
            "compactness_error": 0.02674,
            "concavity_error": 0.03735,
            "concave_points_error": 0.005128,
            "symmetry_error": 0.01951,
            "fractal_dimension_error": 0.004583,
            "worst_radius": 9.965,
            "worst_texture": 27.99,
            "worst_perimeter": 66.61,
            "worst_area": 301.0,
            "worst_smoothness": 0.1086,
            "worst_compactness": 0.1887,
            "worst_concavity": 0.1868,
            "worst_concave_points": 0.02564,
            "worst_symmetry": 0.2376,
            "worst_fractal_dimension": 0.09206,
        },
    },
]


def _predictor(request: Request):
    if getattr(request.app.state, "predictor", None) is None:
        try:
            request.app.state.predictor = load_predictor()
        except ModelNotFoundError as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)
            ) from error
    return request.app.state.predictor


def create_app(predictor=None) -> FastAPI:
    app = FastAPI(
        title="Breast Cancer Risk API",
        version=__version__,
        description="Binary diagnostic risk estimation from fine-needle aspirate features.",
    )
    app.state.predictor = predictor
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app.get("/api/health")
    def health(request: Request) -> dict:
        loaded = getattr(request.app.state, "predictor", None) is not None
        if not loaded:
            try:
                request.app.state.predictor = load_predictor()
                loaded = True
            except ModelNotFoundError:
                loaded = False
        return {
            "status": "ok",
            "service": "breast-cancer-pipeline",
            "version": __version__,
            "model_loaded": loaded,
        }

    @app.get("/api/classes")
    def classes() -> dict:
        return {"classes": [{"label": label, "name": name} for label, name in CLASS_NAMES.items()]}

    @app.get("/api/examples")
    def examples() -> dict:
        return {"examples": EXAMPLES}

    @app.get("/api/model")
    def model_info(request: Request) -> dict:
        return _predictor(request).info()

    @app.post("/api/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest, request: Request) -> dict:
        try:
            return _predictor(request).predict([payload.features], payload.threshold)[0]
        except ValueError as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)
            ) from error

    @app.post("/api/predict/batch", response_model=list[PredictionResponse])
    def predict_batch(payload: BatchPredictionRequest, request: Request) -> list[dict]:
        try:
            return _predictor(request).predict(payload.rows, payload.threshold)
        except ValueError as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)
            ) from error

    if WEB_DIR.exists():
        app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
    return app


app = create_app()
