from __future__ import annotations

import logging
import time

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from src.config import FEATURE_COLUMNS, MODEL_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("heart-disease-api")

REQUEST_COUNT = Counter("api_requests_total", "Total API requests", ["method", "endpoint", "status"])
REQUEST_LATENCY = Histogram("api_request_latency_seconds", "API request latency", ["endpoint"])


class PatientFeatures(BaseModel):
    age: float = Field(..., ge=0, le=120)
    sex: int = Field(..., ge=0, le=1)
    cp: int = Field(..., ge=0, le=4)
    trestbps: float = Field(..., gt=0)
    chol: float = Field(..., gt=0)
    fbs: int = Field(..., ge=0, le=1)
    restecg: int = Field(..., ge=0, le=2)
    thalach: float = Field(..., gt=0)
    exang: int = Field(..., ge=0, le=1)
    oldpeak: float = Field(..., ge=0)
    slope: int = Field(..., ge=0, le=2)
    ca: float = Field(..., ge=0, le=3)
    thal: float = Field(..., ge=0, le=7)


class PredictionResponse(BaseModel):
    prediction: int
    risk_label: str
    confidence: float


def load_model():
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found at {MODEL_PATH}. Run python -m src.train first.")
    return joblib.load(MODEL_PATH)


app = FastAPI(title="Heart Disease Risk API", version="1.0.0")
model = None


@app.on_event("startup")
def startup_event() -> None:
    global model
    model = load_model()
    logger.info("model_loaded path=%s", MODEL_PATH)


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    start = time.perf_counter()
    status = "500"
    try:
        response = await call_next(request)
        status = str(response.status_code)
        return response
    finally:
        elapsed = time.perf_counter() - start
        endpoint = request.url.path
        REQUEST_COUNT.labels(request.method, endpoint, status).inc()
        REQUEST_LATENCY.labels(endpoint).observe(elapsed)
        logger.info("request method=%s endpoint=%s status=%s latency=%.4f", request.method, endpoint, status, elapsed)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PatientFeatures) -> PredictionResponse:
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    row = pd.DataFrame([payload.model_dump()])[FEATURE_COLUMNS]
    probability = float(model.predict_proba(row)[0, 1])
    prediction = int(probability >= 0.5)
    return PredictionResponse(
        prediction=prediction,
        risk_label="heart_disease_risk" if prediction else "no_heart_disease_risk",
        confidence=probability if prediction else 1 - probability,
    )
