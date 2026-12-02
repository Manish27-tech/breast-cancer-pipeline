"""FastAPI request and response schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    features: dict[str, float] = Field(default_factory=dict)
    threshold: float | None = Field(default=None, gt=0, lt=1)


class BatchPredictionRequest(BaseModel):
    rows: list[dict[str, float]] = Field(min_length=1, max_length=100)
    threshold: float | None = Field(default=None, gt=0, lt=1)


class PredictionResponse(BaseModel):
    label: int
    label_name: str
    confidence: float
    malignant_probability: float
    benign_probability: float
    risk_level: str
    threshold: float
    probabilities: dict[str, float]
