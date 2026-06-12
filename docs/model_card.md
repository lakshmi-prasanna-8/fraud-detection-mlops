# Model Card — Fraud Detection Ensemble

## Model overview

| | |
|---|---|
| Type | XGBoost + LightGBM soft-voting ensemble |
| Task | Binary classification (fraud / legitimate) |
| Dataset | Credit card transactions (public Kaggle dataset) |
| Class balance | ~0.17% fraud — addressed with SMOTE oversampling |

## Performance (held-out test set)

| Metric | Score |
|---|---|
| ROC-AUC | 0.977 |
| Average Precision | 0.847 |
| Precision (fraud) | 0.88 |
| Recall (fraud) | 0.81 |
| F1 (fraud) | 0.84 |

## Intended use

Real-time transaction scoring for fraud and AML monitoring.
Designed for regulated financial services environments.

## Explainability

SHAP TreeExplainer provides per-transaction feature attribution.
Top features by mean |SHAP|: V14, V4, V12, V10, V17.
Audit-ready explanation reports generated on every evaluation run.

## Limitations

- V1–V28 are PCA-transformed — original feature names are confidential.
- Performance may degrade on transaction types not present in training data.
- Threshold (default 0.5) should be tuned per business cost matrix.

## Responsible AI

- No demographic data used — model cannot discriminate by protected class.
- All predictions are explainable via SHAP.
- Drift monitored via PSI on feature distributions.
- Model registry in MLflow maintains full version history for audit.
