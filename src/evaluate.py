"""Score a frozen pipeline and calculate test subgroup errors."""
from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .paths import CLEAN, MODEL, REPORTS
from .preprocessing import FEATURES, TARGET, load_cleaned, split_with_audit


def metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or actual.shape != predicted.shape or len(actual) < 2:
        raise ValueError("Metrics require at least two aligned actual/predicted values")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all() or (actual <= 0).any():
        raise ValueError("Metrics require finite predictions and finite, positive actual prices")
    errors = np.abs(actual - predicted)
    mse = mean_squared_error(actual, predicted)
    return {"mae": float(mean_absolute_error(actual, predicted)), "mse": float(mse),
            "rmse": float(np.sqrt(mse)), "r2": float(r2_score(actual, predicted)),
            "mape_percent": float(100 * (errors / actual).mean()),
            "wape_percent": float(100 * errors.sum() / actual.sum())}


def percentage_error_diagnostics(actual, predicted, low_price_threshold=500):
    """Quantify, without filtering the test set, where MAPE gets its weight."""
    actual = np.asarray(actual, dtype=float)
    absolute_pct = np.abs(actual - np.asarray(predicted, dtype=float)) / actual
    low = actual < low_price_threshold
    total = absolute_pct.sum()
    return {"low_price_threshold_usd": low_price_threshold, "low_price_rows": int(low.sum()),
            "low_price_share_of_mape_numerator_percent":
                float(100 * absolute_pct[low].sum() / total) if total else 0.0}


def test_context():
    pipeline = joblib.load(MODEL)
    if sha256(CLEAN.read_bytes()).hexdigest() != pipeline.ev_data_digest_:
        raise ValueError("Cleaned dataset differs from the training snapshot")
    (train, _, test), audit = split_with_audit(load_cleaned(CLEAN))
    if getattr(pipeline, "ev_split_audit_", None) != audit:
        raise ValueError("Saved model split differs from the current rules; retrain with python -m src.train")
    return pipeline, train, test


def evaluate():
    pipeline, train, test = test_context()
    predictor = pipeline.predict(test[FEATURES])
    baseline = np.full(len(test), train[TARGET].median())
    results = {"model": pipeline.ev_model_name_, "split": pipeline.ev_split_summary_,
               "split_audit": pipeline.ev_split_audit_,
               "selected_model": metrics(test[TARGET], predictor),
               "dummy_median": metrics(test[TARGET], baseline),
               "percentage_error_diagnostics": percentage_error_diagnostics(test[TARGET], predictor)}
    (REPORTS / "test_metrics.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
