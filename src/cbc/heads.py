"""Penalised linear read-outs and the shared model-selection protocol.

Model selection protocol (identical for every method in the paper): the
training split is divided 80/20 into fit/validation; the regularisation grid is
scanned on the validation part; the winner is refit on the whole training split
and evaluated exactly once on the untouched test split.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier

from .metrics import primary_score

C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
RIDGE_GRID = [0.1, 1.0, 10.0, 100.0, 1000.0]
LASSO_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]

L1_RATIO = {"l2": 0.0, "l1": 1.0, "en": 0.5}


def linear_head(task: str, penalty: str, strength: float, seed: int = 0):
    """``penalty`` in {l2, l1, en}; ``strength`` is C (clf) or alpha (reg)."""
    if task == "classification":
        if penalty == "l2":
            return LogisticRegression(C=strength, l1_ratio=0.0, solver="lbfgs", max_iter=500, tol=1e-4)
        if penalty == "l1":  # liblinear coordinate descent: ~30x faster than saga on sparse codes
            return SparseLogistic(C=strength, seed=seed)
        return LogisticRegression(C=strength, l1_ratio=0.5, solver="saga", max_iter=150, tol=1e-3,
                                  random_state=seed)
    if penalty == "l2":
        return Ridge(alpha=strength, solver="auto")
    if penalty == "l1":
        return Lasso(alpha=strength, max_iter=3000, tol=1e-3, selection="random", random_state=seed)
    return ElasticNet(alpha=strength, l1_ratio=0.5, max_iter=3000, tol=1e-3, selection="random", random_state=seed)


class SparseLogistic(ClassifierMixin, BaseEstimator):
    """L1 logistic regression (liblinear); one-vs-rest when there are > 2 classes."""

    def __init__(self, C=1.0, seed=0):
        self.C, self.seed = C, seed

    def fit(self, X, y):
        base = LogisticRegression(C=self.C, l1_ratio=1.0, solver="liblinear", tol=1e-3, random_state=self.seed)
        self.classes_ = np.unique(y)
        self.est_ = (base if len(self.classes_) == 2 else OneVsRestClassifier(base)).fit(X, y)
        return self

    @property
    def coef_(self):
        e = self.est_
        return e.coef_ if hasattr(e, "coef_") else np.vstack([m.coef_ for m in e.estimators_])

    def predict(self, X):
        return self.est_.predict(X)

    def predict_proba(self, X):
        return self.est_.predict_proba(X)

    def decision_function(self, X):
        return self.est_.decision_function(X)


def coef_attribution(model, groups) -> list[dict]:
    """Share of |coef| mass and number of non-zeros per cluster block."""
    W = np.atleast_2d(model.coef_)
    absW = np.abs(W).sum(axis=0)
    tot = absW.sum() or 1.0
    out = []
    for g in groups:
        sl = slice(g["start"], g["stop"])
        out.append({"family": g["family"], "k": g["k"], "tag": g["tag"],
                    "mass": float(absW[sl].sum() / tot),
                    "nnz": int((np.abs(W[:, sl]) > 1e-8).any(axis=0).sum()),
                    "width": g["stop"] - g["start"]})
    return out


def default_grid(task: str, penalty: str) -> list[float]:
    if task == "classification":
        return C_GRID
    return RIDGE_GRID if penalty == "l2" else LASSO_GRID


@dataclass
class Selected:
    model: Any
    param: Any
    val_score: float
    fit_seconds: float
    n_fits: int


def select_and_fit(
    make: Callable[[Any], Any], grid: list, X, y, task: str, seed: int,
    val_frac: float = 0.2, transform: Callable | None = None, metric: str | None = None,
) -> Selected:
    """Grid-search ``make(param)`` on a validation split, refit best on all of (X, y)."""
    strat = y if task == "classification" else None
    idx = np.arange(len(y))
    try:
        fit_idx, val_idx = train_test_split(idx, test_size=val_frac, random_state=seed + 991, stratify=strat)
    except ValueError:  # a class too rare to stratify (tiny labelled sets)
        fit_idx, val_idx = train_test_split(idx, test_size=val_frac, random_state=seed + 991)
    t0 = time.perf_counter()
    best = (-np.inf, grid[0])  # if every candidate scores -inf (one-class AUC fold), keep the first
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for p in grid:
            m = make(p).fit(X[fit_idx], y[fit_idx])
            s = primary_score(task, y[val_idx], m, X[val_idx], metric)
            if s > best[0]:
                best = (s, p)
        model = make(best[1]).fit(X, y)
    return Selected(model, best[1], float(best[0]), time.perf_counter() - t0, len(grid) + 1)


def clone_factory(estimator):
    return lambda p: clone(estimator).set_params(**p)
