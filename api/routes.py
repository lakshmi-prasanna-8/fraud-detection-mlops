"""API route handlers."""

from __future__ import annotations

import logging
import time

from fastapi import APIRouter, HTTPException
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

from api.schemas import (
    TransactionRequest, PredictionResponse,
    HealthResponse, BatchRequest, BatchResponse,
)
from model.predict import predict, THRESHOLD
from monitoring.prometheus_metrics import PREDICTION_REQUESTS, PREDICTION_LATENCY, FRAUD_DETECTED

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health():
    try:
        from model.predict import get_model
        get_model()
        model_loaded = True
    except Exception:
        model_loaded = False
    return HealthResponse(status="ok", model_loaded=model_loaded, threshold=THRESHOLD)


@router.post("/predict", response_model=PredictionResponse)
async def predict_transaction(request: TransactionRequest):
    """
    Score a single transaction for fraud probability.
    Returns risk level (LOW / MEDIUM / HIGH) and fraud probability.
    """
    t0 = time.perf_counter()
    try:
        result = predict(request.model_dump())
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("Prediction failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))

    latency_ms = (time.perf_counter() - t0) * 1000
    PREDICTION_REQUESTS.inc()
    PREDICTION_LATENCY.observe(latency_ms / 1000)
    if result["is_fraud"]:
        FRAUD_DETECTED.inc()

    return PredictionResponse(latency_ms=latency_ms, **result)


@router.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(request: BatchRequest):
    """Score multiple transactions in one call."""
    results = []
    for txn in request.transactions:
        t0 = time.perf_counter()
        try:
            result = predict(txn.model_dump())
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
        latency_ms = (time.perf_counter() - t0) * 1000
        results.append(PredictionResponse(latency_ms=latency_ms, **result))

    fraud_count = sum(1 for r in results if r.is_fraud)
    return BatchResponse(
        results=results,
        total=len(results),
        fraud_count=fraud_count,
        fraud_rate=round(fraud_count / len(results), 4) if results else 0,
    )


@router.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
