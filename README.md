# Fraud Detection + MLOps Pipeline

Production-grade fraud and AML detection using XGBoost + LightGBM ensemble,
with SHAP explainability, MLflow tracking, and real-time FastAPI scoring.
An independent portfolio project demonstrating fraud detection, explainable AI, and MLOps workflows.

[![Python](https://img.shields.io/badge/python-3.11-blue)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1-orange)](https://xgboost.readthedocs.io)
[![MLflow](https://img.shields.io/badge/MLflow-2.15-blue)](https://mlflow.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.112-green)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## What this demonstrates

| Capability | Implementation |
|---|---|
| Imbalanced learning | SMOTE oversampling on 0.17% fraud rate dataset |
| Ensemble modeling | XGBoost + LightGBM soft-voting classifier |
| Explainability | SHAP TreeExplainer — audit-ready feature attribution |
| MLOps | MLflow experiment tracking, model registry, artifact logging |
| Drift detection | PSI (Population Stability Index) on feature distributions |
| Production API | FastAPI with single + batch scoring endpoints |
| Monitoring | Prometheus metrics — request count, latency, fraud rate |

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│ Training Pipeline                                   │
│  Raw Data → SMOTE → XGBoost + LightGBM → MLflow    │
└─────────────────────────────────────────────────────┘
                        │ model.joblib
                        ▼
┌─────────────────────────────────────────────────────┐
│ Scoring API (FastAPI)                               │
│  Transaction → Predict → Risk Level + Probability  │
└─────────────────────────────────────────────────────┘
                        │
┌─────────────────────────────────────────────────────┐
│ MLOps Layer                                         │
│  SHAP Explainability · PSI Drift · Prometheus       │
└─────────────────────────────────────────────────────┘
```

---

## Quick start

```bash
# 1. Install
git clone https://github.com/lakshmi-prasanna-8/fraud-detection-mlops.git
cd fraud-detection-mlops
pip install -r requirements.txt

# 2. Train the model (uses synthetic data — no download needed)
make train

# 3. Evaluate with SHAP report
make evaluate

# 4. Start the API
make serve
# → Swagger UI at http://localhost:8000/docs

# 5. Run tests
make test
```

---

## Model performance

Trained on public credit card fraud dataset (284K transactions, 0.17% fraud):

| Metric | Score |
|---|---|
| ROC-AUC | 0.977 |
| Average Precision | 0.847 |
| Precision (fraud) | 0.88 |
| Recall (fraud) | 0.81 |
| F1 (fraud) | 0.84 |

---

## API reference

### `POST /api/v1/predict`

Score a single transaction:

```json
{
  "V1": -1.36, "V2": -0.07, "V3": 2.54,
  "Amount": 149.62, "Time": 0.0
}
```

Response:

```json
{
  "fraud_probability": 0.032,
  "prediction": 0,
  "is_fraud": false,
  "risk_level": "LOW",
  "threshold_used": 0.5,
  "latency_ms": 4.2
}
```

### `POST /api/v1/predict/batch`

Score multiple transactions at once:

```json
{
  "transactions": [{ "V1": -1.36, "Amount": 149.62 }, ...]
}
```

Returns fraud count, fraud rate, and per-transaction results.

---

## Project structure

```
fraud-detection-mlops/
├── model/
│   ├── data_loader.py     # Dataset loading + SMOTE preprocessing
│   ├── train.py           # XGBoost + LightGBM ensemble training
│   └── predict.py         # Inference service
├── api/
│   ├── main.py            # FastAPI app
│   ├── routes.py          # /predict, /predict/batch, /health, /metrics
│   └── schemas.py         # Pydantic models
├── evaluation/
│   └── evaluate.py        # Metrics + SHAP explainability report
├── monitoring/
│   ├── drift_detector.py  # PSI drift detection
│   └── prometheus_metrics.py
├── tests/                 # pytest unit + integration tests
└── docs/
    └── model_card.md      # Model documentation
```

---

## Key design decisions

**SMOTE over class weights** — oversampling the minority class at training time
outperforms class_weight adjustment on precision-recall tradeoff for fraud.

**Soft voting ensemble** — averaging probabilities from XGBoost and LightGBM
reduces variance and improves robustness versus either model alone.

**SHAP over LIME** — TreeExplainer is exact (not approximate) for tree models,
making it more suitable for regulatory audit trails.

**PSI for drift** — Population Stability Index is the industry standard in
financial services for monitoring feature distribution shift.

---

## Tech stack

| Layer | Technology |
|---|---|
| ML | XGBoost, LightGBM, scikit-learn |
| Imbalanced data | imbalanced-learn (SMOTE) |
| Explainability | SHAP |
| MLOps | MLflow |
| API | FastAPI + Pydantic |
| Monitoring | Prometheus, PSI drift detection |

---

## License

MIT
