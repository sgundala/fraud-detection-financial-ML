"""FastAPI application for real-time fraud prediction."""

import json
import os

import joblib
import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException

from config import MODEL_DIR, THRESHOLD_REVIEW, THRESHOLD_DECLINE
from pipeline.db import get_pool, get_customer_history
from pipeline.features import engineer_features_single, FEATURE_COLUMNS
from api.schemas import TransactionRequest, PredictionResponse

# Global state populated at startup
_model = None
_metadata = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model, _metadata

    model_path = os.path.join(MODEL_DIR, "model.joblib")
    meta_path = os.path.join(MODEL_DIR, "metadata.json")

    if not os.path.exists(model_path):
        raise RuntimeError(f"Model not found at {model_path}. Run pipeline/train.py first.")

    _model = joblib.load(model_path)
    with open(meta_path) as f:
        _metadata = json.load(f)

    # Warm up the DB connection pool
    get_pool()

    print(f"Model loaded (trained {_metadata['trained_at']})")
    print(f"Decision threshold: {_metadata['threshold']:.3f}")

    yield

    # Shutdown: close pool
    pool = get_pool()
    pool.closeall()


app = FastAPI(
    title="Fraud Detection API",
    description="Real-time transaction fraud scoring",
    version="1.0.0",
    lifespan=lifespan,
)


def classify(probability: float) -> tuple[str, str]:
    """Map probability to risk_level and decision."""
    if probability >= THRESHOLD_DECLINE:
        return "HIGH", "DECLINE"
    elif probability >= THRESHOLD_REVIEW:
        return "MEDIUM", "REVIEW"
    return "LOW", "APPROVE"


@app.post("/predict", response_model=PredictionResponse)
def predict(txn: TransactionRequest):
    """Score a single transaction for fraud."""
    txn_dict = txn.model_dump()

    # Fetch customer history for aggregate features
    history = get_customer_history(txn.customer_id)

    # Engineer features
    feature_vector = engineer_features_single(txn_dict, history)

    # Predict
    proba = float(_model.predict_proba(feature_vector)[0, 1])
    threshold = _metadata["threshold"]
    is_fraud = proba >= threshold
    risk_level, decision = classify(proba)

    return PredictionResponse(
        transaction_id=txn.transaction_id,
        fraud_probability=round(proba, 4),
        is_fraud=is_fraud,
        risk_level=risk_level,
        decision=decision,
        model_version=_metadata["trained_at"],
        features_used=dict(zip(FEATURE_COLUMNS, feature_vector.flatten().tolist())),
    )


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": _model is not None,
        "model_version": _metadata["trained_at"] if _metadata else None,
    }


@app.get("/model/info")
def model_info():
    if _metadata is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return _metadata
