"""API integration tests."""

import pytest
from unittest.mock import patch
from httpx import AsyncClient, ASGITransport
from api.main import app


SAMPLE_TRANSACTION = {
    "V1": -1.36, "V2": -0.07, "V3": 2.54, "V4": 1.38,
    "V5": -0.34, "V6": 0.46, "V7": 0.24, "V8": 0.10,
    "V9": 0.36, "V10": 0.09, "V11": -0.55, "V12": -0.62,
    "V13": -0.99, "V14": -0.31, "V15": 1.47, "V16": -0.47,
    "V17": 0.21, "V18": 0.03, "V19": 0.40, "V20": 0.25,
    "V21": -0.02, "V22": 0.28, "V23": -0.11, "V24": 0.07,
    "V25": 0.13, "V26": -0.19, "V27": 0.13, "V28": -0.02,
    "Amount": 149.62, "Time": 0.0
}

MOCK_RESULT = {
    "fraud_probability": 0.03,
    "prediction": 0,
    "is_fraud": False,
    "risk_level": "LOW",
    "threshold_used": 0.5,
}


@pytest.mark.asyncio
async def test_health():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_predict():
    with patch("api.routes.predict", return_value=MOCK_RESULT):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/v1/predict", json=SAMPLE_TRANSACTION)
    assert resp.status_code == 200
    data = resp.json()
    assert "fraud_probability" in data
    assert "risk_level" in data
    assert data["risk_level"] in ["LOW", "MEDIUM", "HIGH"]


@pytest.mark.asyncio
async def test_batch_predict():
    with patch("api.routes.predict", return_value=MOCK_RESULT):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/predict/batch",
                json={"transactions": [SAMPLE_TRANSACTION, SAMPLE_TRANSACTION]}
            )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 2
    assert "fraud_rate" in data


@pytest.mark.asyncio
async def test_metrics():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/metrics")
    assert resp.status_code == 200
    assert b"fraud_prediction_requests_total" in resp.content
