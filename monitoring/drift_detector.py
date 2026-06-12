"""
Population Stability Index (PSI) drift detection.
Alerts when live transaction feature distributions shift
from the training distribution — key for AML compliance.
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from monitoring.prometheus_metrics import MODEL_DRIFT_SCORE

logger = logging.getLogger(__name__)
PSI_THRESHOLD = 0.2  # >0.2 = significant drift


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index between two distributions."""
    breakpoints = np.linspace(0, 100, bins + 1)
    expected_pcts = np.histogram(expected, np.percentile(expected, breakpoints))[0] / len(expected)
    actual_pcts = np.histogram(actual, np.percentile(expected, breakpoints))[0] / len(actual)

    # Avoid division by zero
    expected_pcts = np.where(expected_pcts == 0, 0.0001, expected_pcts)
    actual_pcts = np.where(actual_pcts == 0, 0.0001, actual_pcts)

    psi = np.sum((actual_pcts - expected_pcts) * np.log(actual_pcts / expected_pcts))
    return float(psi)


def check_drift(reference_df: pd.DataFrame, live_df: pd.DataFrame) -> dict:
    """
    Compute PSI for each feature and return a drift report.
    PSI < 0.1: no drift. 0.1-0.2: moderate. >0.2: significant.
    """
    results = {}
    for col in reference_df.columns:
        if col in live_df.columns:
            psi = compute_psi(reference_df[col].values, live_df[col].values)
            results[col] = round(psi, 4)

    max_psi = max(results.values()) if results else 0.0
    MODEL_DRIFT_SCORE.set(max_psi)

    drifted = {k: v for k, v in results.items() if v > PSI_THRESHOLD}
    if drifted:
        logger.warning("Drift detected in features: %s", drifted)
    else:
        logger.info("Drift check passed. Max PSI: %.4f", max_psi)

    return {"psi_scores": results, "drifted_features": drifted, "max_psi": max_psi}
