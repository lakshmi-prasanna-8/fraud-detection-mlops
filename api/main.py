"""FastAPI application entry point."""

from __future__ import annotations

import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()
logging.basicConfig(level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper()))

from api.routes import router

app = FastAPI(
    title="Fraud Detection API",
    description=(
        "Production-grade fraud detection using XGBoost + LightGBM ensemble. "
        "Trained on imbalanced financial transaction data with SMOTE, "
        "SHAP explainability, and MLflow experiment tracking."
    ),
    version="1.0.0",
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(router, prefix="/api/v1")


@app.get("/")
async def root():
    return {
        "service": "Fraud Detection API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/v1/health",
    }
