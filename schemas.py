from math import isfinite

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    values: list[float] = Field(
        ...,
        min_length=1,
        description="A single logical inference request. Triton may still batch multiple HTTP requests together.",
    )

    @field_validator("values")
    @classmethod
    def ensure_finite_values(cls, values: list[float]) -> list[float]:
        if not all(isfinite(value) for value in values):
            raise ValueError("All values must be finite numbers.")
        return values


class PredictResponse(BaseModel):
    model_name: str
    input_values: list[float]
    scaled_values: list[float]
    scaled_sum: float


class HealthResponse(BaseModel):
    status: str
    model_name: str
    triton_url: str


class TritonReadyResponse(BaseModel):
    server_ready: bool
    model_ready: bool
    model_name: str
