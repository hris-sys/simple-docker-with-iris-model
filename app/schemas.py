"""Pydantic request/response schemas for the prediction API."""
from typing import List

from pydantic import BaseModel, Field, ConfigDict


class IrisFeatures(BaseModel):
    """A single Iris sample. All measurements are in centimetres and must be positive."""

    model_config = ConfigDict(extra="forbid")

    sepal_length: float = Field(..., gt=0, le=20, description="Sepal length (cm)")
    sepal_width: float = Field(..., gt=0, le=20, description="Sepal width (cm)")
    petal_length: float = Field(..., gt=0, le=20, description="Petal length (cm)")
    petal_width: float = Field(..., gt=0, le=20, description="Petal width (cm)")

    def to_vector(self) -> List[float]:
        return [self.sepal_length, self.sepal_width, self.petal_length, self.petal_width]


class BatchIrisFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    samples: List[IrisFeatures] = Field(..., min_length=1, max_length=1000)


class PredictionResponse(BaseModel):
    predicted_class: str
    predicted_class_index: int
    probabilities: dict[str, float]


class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]


class ModelInfoResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_type: str
    feature_names: List[str]
    target_names: List[str]
    n_features: int


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool


class ErrorResponse(BaseModel):
    error: str
    detail: str
