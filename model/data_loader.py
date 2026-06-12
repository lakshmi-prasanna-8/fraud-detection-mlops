"""
Loads and preprocesses the credit card fraud dataset.
Uses the public Kaggle dataset (creditcard.csv) or generates
synthetic data for demo purposes if the file is not present.

Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- 284,807 transactions, 492 fraudulent (0.17% — heavily imbalanced)
- Features V1-V28 are PCA-transformed for confidentiality
- Amount and Time are original features
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

DATA_PATH = Path("./data/creditcard.csv")


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Load dataset and return train/test splits.
    Falls back to synthetic data if CSV not present.
    """
    if DATA_PATH.exists():
        logger.info("Loading real dataset from %s", DATA_PATH)
        df = pd.read_csv(DATA_PATH)
    else:
        logger.warning("Dataset not found — generating synthetic data for demo")
        df = _generate_synthetic_data()

    df = _preprocess(df)

    X = df.drop("Class", axis=1)
    y = df["Class"]

    fraud_rate = y.mean() * 100
    logger.info(
        "Dataset: %d rows | %d fraud (%.2f%%) | %d features",
        len(df), y.sum(), fraud_rate, X.shape[1]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


def _preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Scale Amount and Time, drop nulls."""
    df = df.dropna()
    scaler = StandardScaler()
    df["Amount"] = scaler.fit_transform(df[["Amount"]])
    df["Time"] = scaler.fit_transform(df[["Time"]])
    return df


def _generate_synthetic_data(n_samples: int = 10000) -> pd.DataFrame:
    """
    Generate synthetic fraud data that mirrors the real dataset structure.
    Used for demo when the Kaggle CSV is not available.
    """
    np.random.seed(42)
    n_fraud = int(n_samples * 0.017)  # 1.7% fraud rate
    n_legit = n_samples - n_fraud

    # Legitimate transactions
    legit = pd.DataFrame(
        np.random.randn(n_legit, 28),
        columns=[f"V{i}" for i in range(1, 29)]
    )
    legit["Amount"] = np.random.exponential(50, n_legit)
    legit["Time"] = np.sort(np.random.uniform(0, 172800, n_legit))
    legit["Class"] = 0

    # Fraudulent transactions — different distribution
    fraud = pd.DataFrame(
        np.random.randn(n_fraud, 28) * 2 + 1,
        columns=[f"V{i}" for i in range(1, 29)]
    )
    fraud["Amount"] = np.random.exponential(120, n_fraud)
    fraud["Time"] = np.random.uniform(0, 172800, n_fraud)
    fraud["Class"] = 1

    df = pd.concat([legit, fraud], ignore_index=True).sample(frac=1, random_state=42)
    logger.info("Generated synthetic dataset: %d rows (%d fraud)", len(df), n_fraud)
    return df
