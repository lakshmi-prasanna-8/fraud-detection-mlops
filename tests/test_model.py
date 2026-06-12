"""Unit tests for model training and prediction."""

import pytest
import numpy as np
import pandas as pd
from model.data_loader import _generate_synthetic_data, _preprocess, load_data


def test_synthetic_data_shape():
    df = _generate_synthetic_data(n_samples=1000)
    assert len(df) == 1000
    assert "Class" in df.columns
    assert df["Class"].isin([0, 1]).all()


def test_synthetic_data_fraud_rate():
    df = _generate_synthetic_data(n_samples=10000)
    fraud_rate = df["Class"].mean()
    assert 0.01 <= fraud_rate <= 0.05


def test_preprocess_no_nulls():
    df = _generate_synthetic_data(n_samples=500)
    df = _preprocess(df)
    assert df.isnull().sum().sum() == 0


def test_load_data_split():
    X_train, X_test, y_train, y_test = load_data()
    assert len(X_train) > len(X_test)
    assert X_train.shape[1] == X_test.shape[1]
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)


def test_load_data_features():
    X_train, _, _, _ = load_data()
    expected_cols = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]
    for col in expected_cols:
        assert col in X_train.columns
