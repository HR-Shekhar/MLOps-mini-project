"""FastAPI prediction service for MP137 --- Village Milk Collection (Patna)."""

import json
import logging
import sys
import time
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON for stdout."""

    def format(self, record: logging.LogRecord) -> str:
        log_payload = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra_data") and isinstance(record.extra_data, dict):
            log_payload.update(record.extra_data)
        return json.dumps(log_payload)


def setup_json_logger() -> logging.Logger:
    """Configure structured JSON logger writing exclusively to stdout."""
    logger = logging.getLogger("mp137_api")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    return logger


logger = setup_json_logger()

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.joblib"
_model = None


def get_model():
    """Lazy-load the champion model from models/model.joblib."""
    global _model
    if _model is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Champion model not found at {MODEL_PATH}")
        _model = joblib.load(MODEL_PATH)
    return _model


class MilkPredictionRequest(BaseModel):
    """Input schema enforcing Patna District Dairy Cooperative validation rules."""

    cows: int = Field(..., ge=5, description="Cows registered at the centre (must be >= 5)")
    buffaloes: int = Field(..., ge=0, description="Buffaloes registered at the centre")
    fodder_price_rs: float = Field(..., gt=0, description="Green fodder price in rupees per kg")
    temp_c: float = Field(..., description="Maximum temperature in degrees Celsius")
    vet_visits: int = Field(..., ge=0, description="Vet visits this month")
    feed_kg: float = Field(..., ge=0, le=5000, description="Cattle feed sold in kg (must be <= 5000)")
    breed_mix: Literal["mixed", "crossbred", "desi"] | str = Field(..., description="Main breed")
    village_cluster: str = Field(..., description="Cluster of villages (Cluster A, Cluster B, Cluster C)")


class MilkPredictionResponse(BaseModel):
    """Prediction response payload."""

    prediction: float


app = FastAPI(
    title="MP137 Village Milk Collection API",
    description="Predicts daily milk collection (litres_per_day) for Patna District Dairy Cooperative.",
    version="1.0.0",
)


@app.get("/health")
def health():
    """Health check endpoint for Kubernetes readiness and liveness probes."""
    return {"status": "ok"}


@app.post("/predict", response_model=MilkPredictionResponse)
def predict(request: MilkPredictionRequest):
    """Predict daily milk collection in litres."""
    start_time = time.perf_counter()
    try:
        model = get_model()
        input_df = pd.DataFrame([request.model_dump()])
        pred_value = float(model.predict(input_df)[0])
    except FileNotFoundError as exc:
        logger.error("Model file missing", extra={"extra_data": {"error": str(exc)}})
        raise HTTPException(status_code=503, detail="Model not available") from exc
    except Exception as exc:
        logger.error("Prediction failed", extra={"extra_data": {"error": str(exc)}})
        raise HTTPException(status_code=500, detail="Prediction failed") from exc

    latency_ms = round((time.perf_counter() - start_time) * 1000, 3)
    logger.info(
        "prediction_served",
        extra={
            "extra_data": {
                "event": "predict",
                "village_cluster": request.village_cluster,
                "breed_mix": request.breed_mix,
                "prediction_litres": round(pred_value, 2),
                "latency_ms": latency_ms,
            }
        },
    )
    return MilkPredictionResponse(prediction=round(pred_value, 4))
