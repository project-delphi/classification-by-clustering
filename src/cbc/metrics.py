"""Metrics. Primary score: accuracy (classification) and R^2 (regression)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)


def primary_score(task, y_true, model, X) -> float:
    pred = model.predict(X)
    return float(accuracy_score(y_true, pred) if task == "classification" else r2_score(y_true, pred))


def full_metrics(task, y_true, model, X, y_std: float = 1.0) -> dict:
    pred = model.predict(X)
    if task == "classification":
        out = {
            "accuracy": float(accuracy_score(y_true, pred)),
            "macro_f1": float(f1_score(y_true, pred, average="macro")),
        }
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(X)
                out["log_loss"] = float(log_loss(y_true, proba, labels=np.arange(proba.shape[1])))
            except Exception:  # noqa: BLE001 - e.g. a class missing from training
                pass
        out["score"] = out["accuracy"]
        return out
    return {
        "r2": float(r2_score(y_true, pred)),
        # errors reported in the dataset's original units
        "rmse": float(root_mean_squared_error(y_true, pred) * y_std),
        "mae": float(mean_absolute_error(y_true, pred) * y_std),
        "score": float(r2_score(y_true, pred)),
    }
