"""
Prediction service — loads trained model and runs inference.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

MODEL_PATH = Path(os.getenv("MODEL_PATH", "./data/model.joblib"))
THRESHOLD = float(os.getenv("THRESHOLD", 0.5))

_model = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run 'make train' first."
            )
        _model = joblib.load(MODEL_PATH)
        logger.info("Model loaded from %s", MODEL_PATH)
    return _model


def predict(features: dict) -> dict:
    """
    Run fraud prediction on a single transaction.
    Returns prediction, probability, and risk label.
    """
    model = get_model()
    df = pd.DataFrame([features])
    proba = model.predict_proba(df)[:, 1][0]
    prediction = int(proba >= THRESHOLD)

    risk = "HIGH" if proba >= 0.7 else "MEDIUM" if proba >= 0.4 else "LOW"

    return {
        "fraud_probability": round(float(proba), 4),
        "prediction": prediction,
        "is_fraud": bool(prediction),
        "risk_level": risk,
        "threshold_used": THRESHOLD,
    }
