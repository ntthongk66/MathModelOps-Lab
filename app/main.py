from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException

from app.model_service import ModelNotReadyError, Predictor
from app.schemas import HealthResponse, PredictRequest, PredictResponse


app = FastAPI(title="MathModelOps Lab", version="0.1.0")


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    artifact_path = Path(os.getenv("MODEL_ARTIFACT_PATH", "models/polynomial_model.joblib"))
    return Predictor.from_artifact(artifact_path)


def predictor_dependency() -> Predictor:
    try:
        return get_predictor()
    except (FileNotFoundError, ModelNotReadyError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        get_predictor()
        return HealthResponse(status="ok", model_loaded=True)
    except (FileNotFoundError, ModelNotReadyError):
        return HealthResponse(status="degraded", model_loaded=False)


@app.post("/predict", response_model=PredictResponse)
def predict(
    request: PredictRequest,
    predictor: Predictor = Depends(predictor_dependency),
) -> PredictResponse:
    y_hat = predictor.predict(request.x)
    return PredictResponse(x=request.x, y_hat=y_hat, model_version=predictor.version)
