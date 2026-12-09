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


def linear_head(task: str, penalty: str, strength: float, seed: int = 0, class_weight=None):
    """``penalty`` in {l2, l1, en}; ``strength`` is C (clf) or alpha (reg).

    ``class_weight`` (classification only): None, "balanced" (each class weighted by n / (n_classes * n_c),
    so every class carries the same total weight in the loss) or a {class: weight} dict.
    """
    if task == "classification":
        if penalty == "l2":
            return LogisticRegression(C=strength, l1_ratio=0.0, solver="lbfgs", max_iter=500, tol=1e-4,
                                      class_weight=class_weight)
        if penalty == "l1":  # liblinear coordinate descent: ~30x faster than saga on sparse codes
            return SparseLogistic(C=strength, seed=seed, class_weight=class_weight)
        return LogisticRegression(C=strength, l1_ratio=0.5, solver="saga", max_iter=150, tol=1e-3,
                                  random_state=seed, class_weight=class_weight)
    if penalty == "l2":
        return Ridge(alpha=strength, solver="auto")
    if penalty == "l1":
        return Lasso(alpha=strength, max_iter=3000, tol=1e-3, selection="random", random_state=seed)
    return ElasticNet(alpha=strength, l1_ratio=0.5, max_iter=3000, tol=1e-3, selection="random", random_state=seed)


class SparseLogistic(ClassifierMixin, BaseEstimator):
    """L1 logistic regression (liblinear); one-vs-rest when there are > 2 classes."""

    def __init__(self, C=1.0, seed=0, class_weight=None):
        self.C, self.seed, self.class_weight = C, seed, class_weight

    def fit(self, X, y):
        self.classes_, counts = np.unique(y, return_counts=True)
        sw = None
        if self.class_weight is not None:  # weight rows by their true class, also inside one-vs-rest
            cw = (dict(zip(self.classes_, len(y) / (len(self.classes_) * counts)))
                  if self.class_weight == "balanced" else self.class_weight)
            sw = np.array([cw.get(c, 1.0) for c in self.classes_])[np.searchsorted(self.classes_, y)]
        base = LogisticRegression(C=self.C, l1_ratio=1.0, solver="liblinear", tol=1e-3, random_state=self.seed)
        if len(self.classes_) == 2:
            self.est_ = base.fit(X, y, sample_weight=sw)
        else:
            self.est_ = OneVsRestClassifier(base).fit(X, y) if sw is None else _WeightedOvR(base).fit(X, y, sw)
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


class _WeightedOvR:
    """One-vs-rest with per-row weights (OneVsRestClassifier does not route sample_weight by default)."""

    def __init__(self, base):
        self.base = base

    def fit(self, X, y, sw):
        self.classes_ = np.unique(y)
        self.estimators_ = [clone(self.base).fit(X, (y == c).astype(int), sample_weight=sw) for c in self.classes_]
        return self

    @property
    def coef_(self):
        return np.vstack([m.coef_ for m in self.estimators_])

    def decision_function(self, X):
        return np.column_stack([m.decision_function(X) for m in self.estimators_])

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]

    def predict_proba(self, X):  # normalised one-vs-rest probabilities, as OneVsRestClassifier does
        P = np.column_stack([m.predict_proba(X)[:, 1] for m in self.estimators_])
        return P / np.maximum(P.sum(axis=1, keepdims=True), 1e-12)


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
