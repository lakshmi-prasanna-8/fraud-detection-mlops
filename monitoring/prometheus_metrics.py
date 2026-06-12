from prometheus_client import Counter, Histogram, Gauge

PREDICTION_REQUESTS = Counter("fraud_prediction_requests_total", "Total prediction requests")
PREDICTION_LATENCY = Histogram("fraud_prediction_latency_seconds", "Prediction latency",
                               buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5])
FRAUD_DETECTED = Counter("fraud_detected_total", "Total transactions flagged as fraud")
MODEL_DRIFT_SCORE = Gauge("fraud_model_drift_score", "PSI drift score (0=stable)")
