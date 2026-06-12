"""
Fraud detection model training pipeline.
Mirrors production ML work at JPMorgan Chase and Sonata Software.

Key techniques:
- XGBoost + LightGBM ensemble on imbalanced data
- SMOTE oversampling to handle 0.17% fraud rate
- MLflow experiment tracking with full artifact logging
- SHAP explainability for regulatory compliance
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import shap
from dotenv import load_dotenv
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import (
    classification_report,
    average_precision_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from model.data_loader import load_data

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = Path(os.getenv("MODEL_PATH", "./data/model.joblib"))
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT_NAME", "fraud-detection")


def train():
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    logger.info("Loading data...")
    X_train, X_test, y_train, y_test = load_data()

    logger.info("Applying SMOTE to handle class imbalance...")
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    logger.info(
        "After SMOTE: %d samples (%d fraud, %d legit)",
        len(y_resampled), y_resampled.sum(), (y_resampled == 0).sum()
    )

    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=1,
        use_label_encoder=False,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )

    lgbm = LGBMClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    ensemble = VotingClassifier(
        estimators=[("xgb", xgb), ("lgbm", lgbm)],
        voting="soft",
        weights=[1, 1],
    )

    params = {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.05,
        "smote": True,
        "ensemble": "XGBoost + LightGBM",
        "voting": "soft",
    }

    with mlflow.start_run(run_name="fraud-ensemble") as run:
        mlflow.log_params(params)

        logger.info("Training ensemble model...")
        ensemble.fit(X_resampled, y_resampled)

        y_pred = ensemble.predict(X_test)
        y_proba = ensemble.predict_proba(X_test)[:, 1]

        metrics = {
            "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
            "avg_precision": round(average_precision_score(y_test, y_proba), 4),
            "f1": round(f1_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred), 4),
            "recall": round(recall_score(y_test, y_pred), 4),
        }

        mlflow.log_metrics(metrics)
        logger.info("Metrics: %s", metrics)
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

        # SHAP explainability — key for regulated industry compliance
        logger.info("Computing SHAP values for explainability...")
        xgb_model = ensemble.estimators_[0]
        explainer = shap.TreeExplainer(xgb_model)
        shap_values = explainer.shap_values(X_test[:200])
        mean_shap = pd.Series(
            np.abs(shap_values).mean(axis=0),
            index=X_test.columns
        ).sort_values(ascending=False)

        shap_path = Path("./data/shap_importance.csv")
        mean_shap.to_csv(shap_path)
        mlflow.log_artifact(str(shap_path))
        logger.info("Top 5 features by SHAP:\n%s", mean_shap.head())

        # Save model
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(ensemble, MODEL_PATH)
        mlflow.sklearn.log_model(ensemble, "model")
        logger.info("Model saved to %s | MLflow run: %s", MODEL_PATH, run.info.run_id)

    return metrics


if __name__ == "__main__":
    train()
