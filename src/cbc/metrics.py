"""Metrics. Primary score: accuracy (classification), ROC-AUC (imbalanced binary sets) or R^2 (regression).

The primary metric is a property of the dataset (``data.Spec.metric``), so every method on a dataset
is selected and scored by the same criterion.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)


def positive_score(model, X) -> np.ndarray:
    """A ranking score for the positive class: P(y=1) when available, else the decision function."""
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)
        except (AttributeError, NotImplementedError):  # e.g. SVC without probability estimates
            proba = None
        if proba is not None:
            # a model fit on one class has one column: a constant score, i.e. AUC 0.5
            return proba[:, 1] if proba.shape[1] > 1 else np.zeros(len(proba))
    s = model.decision_function(X)
    return s if s.ndim == 1 else s[:, 1]


def _default(task: str, metric: str | None) -> str:
    return metric or ("accuracy" if task == "classification" else "r2")


def primary_score(task, y_true, model, X, metric: str | None = None) -> float:
    metric = _default(task, metric)
    if metric == "auc":
        if len(np.unique(y_true)) < 2:  # a one-class validation fold: AUC undefined, rank this candidate last
            return float("-inf")
        return float(roc_auc_score(y_true, positive_score(model, X)))
    pred = model.predict(X)
    if metric == "balanced_accuracy":  # mean per-class recall: used to select C when the classes are re-weighted
        return float(balanced_accuracy_score(y_true, pred))
    return float(accuracy_score(y_true, pred) if metric == "accuracy" else r2_score(y_true, pred))


def full_metrics(task, y_true, model, X, y_std: float = 1.0, metric: str | None = None) -> dict:
    metric = _default(task, metric)
    pred = model.predict(X)
    if task == "classification":
        out = {
            "accuracy": float(accuracy_score(y_true, pred)),
            "macro_f1": float(f1_score(y_true, pred, average="macro")),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        }
        if len(np.unique(y_true)) == 2:  # the rarer class is the one an imbalanced task cares about
            minority = int(np.argmin(np.bincount(np.asarray(y_true, dtype=int))))
            out["minority_recall"] = float(np.mean(pred[y_true == minority] == minority))
            out["minority_f1"] = float(f1_score(y_true, pred, pos_label=minority, average="binary",
                                                zero_division=0.0))
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(X)
                out["log_loss"] = float(log_loss(y_true, proba, labels=np.arange(proba.shape[1])))
            except Exception:  # noqa: BLE001 - e.g. a class missing from training
                pass
        if len(np.unique(y_true)) == 2 and (metric == "auc" or len(getattr(model, "classes_", [])) == 2):
            try:
                out["auc"] = float(roc_auc_score(y_true, positive_score(model, X)))
            except Exception:  # noqa: BLE001
                pass
        # AUC is undefined on a one-class test split; report NaN rather than failing the task
        out["score"] = out.get("auc", float("nan")) if metric == "auc" else out["accuracy"]
        out["metric"] = metric
        return out
    return {
        "r2": float(r2_score(y_true, pred)),
        # errors reported in the dataset's original units
        "rmse": float(root_mean_squared_error(y_true, pred) * y_std),
        "mae": float(mean_absolute_error(y_true, pred) * y_std),
        "score": float(r2_score(y_true, pred)),
        "metric": metric,
    }
