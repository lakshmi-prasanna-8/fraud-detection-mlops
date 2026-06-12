"""
Model evaluation with full classification metrics + SHAP explainability report.
Logs everything to MLflow for audit trail — mirrors compliance requirements
at JPMorgan Chase and Sonata Software.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import shap
from dotenv import load_dotenv
from sklearn.metrics import (
    classification_report, roc_auc_score,
    average_precision_score, confusion_matrix,
)

from model.data_loader import load_data

load_dotenv()
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

MODEL_PATH = Path(os.getenv("MODEL_PATH", "./data/model.joblib"))


def evaluate():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run 'make train' first.")

    model = joblib.load(MODEL_PATH)
    _, X_test, _, y_test = load_data()

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "avg_precision": round(average_precision_score(y_test, y_proba), 4),
    }

    print("\n=== Evaluation Report ===")
    print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))
    print(f"ROC-AUC:           {metrics['roc_auc']}")
    print(f"Average Precision: {metrics['avg_precision']}")

    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:\n{cm}")
    tn, fp, fn, tp = cm.ravel()
    print(f"True Negatives:  {tn} | False Positives: {fp}")
    print(f"False Negatives: {fn} | True Positives:  {tp}")

    # SHAP report
    print("\n=== SHAP Feature Importance ===")
    xgb_model = model.estimators_[0]
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test[:500])
    importance = pd.Series(
        np.abs(shap_values).mean(axis=0),
        index=X_test.columns
    ).sort_values(ascending=False)
    print(importance.head(10).to_string())

    # Log to MLflow
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "mlruns"))
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "fraud-detection"))
    with mlflow.start_run(run_name="evaluation"):
        mlflow.log_metrics(metrics)
        shap_path = Path("./data/shap_eval.csv")
        importance.to_csv(shap_path)
        mlflow.log_artifact(str(shap_path))
        logger.info("Evaluation logged to MLflow")

    return metrics


if __name__ == "__main__":
    evaluate()
