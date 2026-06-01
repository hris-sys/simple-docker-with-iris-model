"""FastAPI application exposing the Iris classification model."""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.model import IrisModel, ModelNotLoadedError, PredictionError
from app.schemas import (
    BatchIrisFeatures,
    BatchPredictionResponse,
    HealthResponse,
    IrisFeatures,
    ModelInfoResponse,
    PredictionResponse,
)

model = IrisModel()


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        model.load()
    except FileNotFoundError as exc:
        print(f"[startup] Warning: {exc}")
    yield


app = FastAPI(
    title="Iris ML Prediction API",
    description="REST API serving a scikit-learn RandomForest classifier for the Iris dataset.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"error": "validation_error", "detail": exc.errors()},
    )


@app.exception_handler(ModelNotLoadedError)
async def model_not_loaded_handler(_: Request, exc: ModelNotLoadedError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"error": "model_not_loaded", "detail": str(exc)},
    )


@app.exception_handler(PredictionError)
async def prediction_error_handler(_: Request, exc: PredictionError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"error": "prediction_error", "detail": str(exc)},
    )


@app.get("/", tags=["meta"])
def root() -> dict:
    return {
        "name": "Iris ML Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": ["/health", "/model/info", "/predict", "/predict/batch"],
    }


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if model.is_loaded else "degraded",
        model_loaded=model.is_loaded,
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["model"])
def model_info() -> ModelInfoResponse:
    if not model.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded.",
        )
    return ModelInfoResponse(
        model_type=model.model_type,
        feature_names=model.feature_names,
        target_names=model.target_names,
        n_features=len(model.feature_names),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["model"])
def predict(features: IrisFeatures) -> PredictionResponse:
    result = model.predict([features.to_vector()])[0]
    return PredictionResponse(**result)


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["model"])
def predict_batch(payload: BatchIrisFeatures) -> BatchPredictionResponse:
    vectors = [s.to_vector() for s in payload.samples]
    results = model.predict(vectors)
    return BatchPredictionResponse(predictions=[PredictionResponse(**r) for r in results])
