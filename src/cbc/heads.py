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


class GroupLasso(BaseEstimator):
    """Penalised linear read-out fit by accelerated proximal gradient: the group lasso, or the elastic net.

    Minimises ``loss(X W + b) + lam * (l1_ratio * sum_g c_g ||W_g||_F + (1 - l1_ratio) / 2 * ||W||_F^2)``, where
    ``loss`` is the mean multinomial log-loss (classification) or half the mean squared error (regression) and the
    intercept ``b`` is not penalised.

    * ``groups`` = the code's blocks (dicts with ``start``/``stop``), ``l1_ratio=1``: the **group lasso**, with
      ``c_g = sqrt(block width)``. A group spans every class, so a clustering is used for all classes or for none.
      With the squared penalty ``(sum_g c_g ||W_g||)^2``, which traces the same path, it is multiple kernel learning
      over the blocks' kernels (Bach 2008): the read-out learns one non-negative weight per clustering.
    * ``groups="elementwise"``, ``0 < l1_ratio < 1``: the **elastic net** (every coefficient its own group, c = 1).

    ``ratio`` sets ``lam = ratio * lam_max``, where ``lam_max`` is the smallest penalty that zeroes every coefficient
    on the data being fit, so one grid of ratios fits every dataset. The solver is FISTA with backtracking and
    gradient-based restarts [Beck and Teboulle 2009]. ``warm`` (a dict shared by the estimators of one grid search)
    starts each fit from a nearby solution (the same ratio fit on other rows, else the last fit); the problem is convex,
    so this changes the speed, not the answer.
    """

    def __init__(self, groups=None, task="classification", ratio=0.1, l1_ratio=1.0, max_iter=10000, tol=1e-6,
                 warm=None):
        self.groups, self.task, self.ratio, self.l1_ratio = groups, task, ratio, l1_ratio
        self.max_iter, self.tol, self.warm = max_iter, tol, warm

    # -- loss pieces ---------------------------------------------------------------------------------------
    def _target(self, y):
        if self.task == "classification":
            self.classes_, yi = np.unique(y, return_inverse=True)
            Y = np.zeros((len(y), len(self.classes_)))
            Y[np.arange(len(y)), yi] = 1.0
            return Y
        return np.asarray(y, dtype=np.float64)[:, None]

    def _grad(self, X, W, b, Y, XW=None):
        """Loss value and gradients with respect to W and b (mean over rows), ridge part included.

        ``XW`` is ``X @ W`` when the caller already has it (it saves one sparse product)."""
        Z = (np.asarray(X @ W) if XW is None else XW) + b
        n = len(Y)
        if self.task == "classification":
            Z = Z - Z.max(axis=1, keepdims=True)
            E = np.exp(Z)
            S = E.sum(axis=1, keepdims=True)
            P = E / S
            loss = float((np.log(S).ravel() - (Z * Y).sum(axis=1)).mean())
            R = (P - Y) / n
        else:
            R0 = Z - Y
            loss = 0.5 * float((R0 ** 2).mean())
            R = R0 / n
        G = np.asarray(X.T @ R)
        if self.ridge_:
            loss += 0.5 * self.ridge_ * float(np.sum(W * W))
            G = G + self.ridge_ * W
        return loss, G, R.sum(axis=0)

    def _loss(self, X, W, b, Y, XW=None):
        Z = (np.asarray(X @ W) if XW is None else XW) + b
        if self.task == "classification":
            m = Z.max(axis=1, keepdims=True)
            out = float((np.log(np.exp(Z - m).sum(axis=1)) + m.ravel() - (Z * Y).sum(axis=1)).mean())
        else:
            out = 0.5 * float(((Z - Y) ** 2).mean())
        return out + 0.5 * self.ridge_ * float(np.sum(W * W))

    def _prox(self, W, t):
        if self.slices_ is None:  # elementwise: soft-thresholding
            return np.sign(W) * np.maximum(np.abs(W) - t * self.weights_, 0.0)
        for (a, z), w in zip(self.slices_, self.weights_, strict=True):
            nrm = np.linalg.norm(W[a:z])
            W[a:z] *= max(0.0, 1.0 - t * w / nrm) if nrm > 0 else 0.0
        return W

    def penalty(self) -> float:
        """The fitted model's penalty term (for checking convergence against the objective)."""
        W = self.W_
        if self.slices_ is None:
            g = float(self.weights_ * np.abs(W).sum())
        else:
            g = sum(w * np.linalg.norm(W[a:z]) for (a, z), w in zip(self.slices_, self.weights_, strict=True))
        return g + 0.5 * self.ridge_ * float(np.sum(W * W))

    # -- fit -------------------------------------------------------------------------------------------------
    def fit(self, X, y):
        import scipy.sparse as sp
        from scipy.sparse.linalg import svds

        X = sp.csr_matrix(X, dtype=np.float64) if sp.issparse(X) else np.asarray(X, dtype=np.float64)
        Y = self._target(y)
        n, p = X.shape
        if isinstance(self.groups, str) and self.groups == "elementwise":
            self.slices_, c = None, None
        else:
            groups = self.groups or [{"start": j, "stop": j + 1} for j in range(p)]
            self.slices_ = [(g["start"], g["stop"]) for g in groups]
            c = np.array([np.sqrt(z - a) for a, z in self.slices_])
        # intercept-only optimum, then the smallest lam at which W = 0 is optimal (the ridge part has no say there)
        b0 = (np.log(np.maximum(Y.mean(axis=0), 1e-12)) if self.task == "classification" else Y.mean(axis=0))
        self.ridge_ = 0.0
        _, G, _ = self._grad(X, np.zeros((p, Y.shape[1])), b0, Y)
        a1 = max(self.l1_ratio, 1e-12)
        if self.slices_ is None:
            self.lam_max_ = float(np.abs(G).max() / a1)
        else:
            self.lam_max_ = float(max(np.linalg.norm(G[a:z]) / ci for (a, z), ci in zip(self.slices_, c, strict=True))
                                  / a1)
        lam = self.ratio * self.lam_max_
        self.weights_ = lam * self.l1_ratio * (1.0 if c is None else c)
        self.ridge_ = lam * (1.0 - self.l1_ratio)
        # FISTA with backtracking: start from a fraction of the global Lipschitz bound ||[X 1]||^2 / n (halved for the
        # softmax), double the curvature estimate L until the quadratic upper bound holds, and let it relax by 10%
        # each step, because the bound is loose and a fixed 1/L step crawls on ill-conditioned codes.
        smax = float(svds(X, k=1, return_singular_vectors=False)[0]) if min(n, p) > 1 else float(np.linalg.norm(
            X.toarray() if sp.issparse(X) else X))
        L_max = (smax ** 2 + n) / n * (0.5 if self.task == "classification" else 1.0) + self.ridge_
        L = 0.05 * L_max
        shape = (p, Y.shape[1])
        start = None
        if self.warm is not None:  # this ratio's solution on other rows (the refit), else the last one fitted
            start = self.warm.get(("ratio", self.ratio)) or self.warm.get("last")
        if start is not None and start[0].shape == shape:
            W, b = start[0].copy(), start[1].copy()
        else:
            W, b = np.zeros(shape), b0.copy()
        V, c_, mom = W.copy(), b.copy(), 1.0
        # X @ W is cached and X @ V formed from the last two products (V is their linear combination), so an
        # accepted step costs two sparse products, X @ W_new and X.T @ R; refreshed exactly every 50 steps.
        XW = np.asarray(X @ W)
        XV = XW.copy()
        n_iter, converged = 0, False
        for _ in range(self.max_iter):
            n_iter += 1
            if n_iter % 50 == 0:
                XV = np.asarray(X @ V)
            f_v, GW, Gb = self._grad(X, V, c_, Y, XW=XV)
            L = max(0.9 * L, 1e-12)
            while True:
                t = 1.0 / L
                W_new = self._prox(V - t * GW, t)
                b_new = c_ - t * Gb
                dW, db = W_new - V, b_new - c_
                XW_new = np.asarray(X @ W_new)
                f_new = self._loss(X, W_new, b_new, Y, XW=XW_new)
                quad = f_v + np.sum(GW * dW) + np.sum(Gb * db) + 0.5 * L * (np.sum(dW ** 2) + np.sum(db ** 2))
                if f_new <= quad + 1e-12 * abs(f_v) or L >= L_max:
                    break
                L = min(2.0 * L, L_max)
            if np.sum((V - W_new) * (W_new - W)) + np.sum((c_ - b_new) * (b_new - b)) > 0:  # restart momentum
                mom = 1.0
            mom_new = (1.0 + np.sqrt(1.0 + 4.0 * mom * mom)) / 2.0
            beta = (mom - 1.0) / mom_new
            step = np.sqrt(np.sum((W_new - W) ** 2) + np.sum((b_new - b) ** 2))
            scale = max(1e-12, np.sqrt(np.sum(W_new ** 2) + np.sum(b_new ** 2)))
            V, c_ = W_new + beta * (W_new - W), b_new + beta * (b_new - b)
            XV = XW_new + beta * (XW_new - XW)
            W, b, XW, mom = W_new, b_new, XW_new, mom_new
            if step / scale < self.tol:
                converged = True
                break
        self.n_iter_, self.converged_ = n_iter, converged
        self.W_, self.intercept_ = W, b
        if self.warm is not None:
            self.warm["last"] = self.warm[("ratio", self.ratio)] = (W.copy(), b.copy())
        self.group_norms_ = (np.abs(W).sum(axis=1) if self.slices_ is None
                             else np.array([np.linalg.norm(W[a:z]) for a, z in self.slices_]))
        return self

    @property
    def coef_(self):
        return self.W_.T  # (n_classes, n_features), as scikit-learn's linear models

    def decision_function(self, X):
        Z = np.asarray(X @ self.W_) + self.intercept_
        return Z if self.task == "classification" else Z.ravel()

    def predict_proba(self, X):
        Z = self.decision_function(X)
        Z = Z - Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(axis=1, keepdims=True)

    def predict(self, X):
        Z = self.decision_function(X)
        return self.classes_[Z.argmax(axis=1)] if self.task == "classification" else Z


# lam / lam_max: six values, as the lasso grid. The larger ratios zero out most of the code (41% on Letter at 0.3);
# the best fits sit at small ratios, so the grid spans 0.03 down to 1e-4.
GL_GRID = [0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001]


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
