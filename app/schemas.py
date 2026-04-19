from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    x: float = Field(
        ...,
        ge=-6.283185307,
        le=6.283185307,
        description="Input value x in radians. Expected range is [-2*pi, 2*pi].",
    )


class PredictResponse(BaseModel):
    x: float
    y_hat: float
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
