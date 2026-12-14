"""Penalised linear read-outs and the shared model-selection protocol.

Model selection protocol (identical for every method in the paper): the
training split is divided 80/20 into fit/validation; the regularisation grid is
scanned on the validation part; the winner is refit on the whole training split
and evaluated exactly once on the untouched test split.

Two grids exist. The v1-v5 experiments used five penalty values (``C_GRID``, ``RIDGE_GRID``). Reviewers showed that
these bind: the selected value sat on a grid edge in up to 94% of fits for some methods. The v6 ("wide") protocol
widens every L2 path by two decades on each side (``WIDE_C_GRID``, ``WIDE_RIDGE_GRID``). Wide-protocol fits also
densify a sparse design when it is dense enough and small enough (``as_dense_if_cheap``): a triangle code is about
half non-zero, and BLAS on the dense array fits the same model about 20x faster than scipy's sparse products.

The v6 protocol also runs L2 logistic fits to convergence. scikit-learn's default lbfgs tolerance (1e-4, used in
v1-v5) stops early on weak-signal, imbalanced sets: the gradient of the averaged loss is already below it at nearly
zero weights (one Nystrom fit on fremtpl stopped after 6 iterations with test AUC 0.50; at 1e-6 it took 685 and
reached 0.60), and accuracy moved by 1-2 points on phoneme. Wide-protocol fits use ``WIDE_LOGISTIC_TOL`` (1e-8 gives
the same scores) and warm-start each penalty from the previous one's solution, which changes the speed, not the
optimum (the objective is strictly convex). The iteration limit (``WIDE_LOGISTIC_MAX_ITER``) is high enough for the
weakest penalty on the hardest set: on covertype (7 classes, 40,000 rows, 2,720 columns) a C = 1e4 fit needs about
9,600 iterations, and stopping it at 5,000 cost 0.55 accuracy points. Every fit's iterations are recorded, the
validation path's as well as the final refit's (``solver_info``), so a fit stopped by the limit is never silent.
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
# v6: the same paths, two decades wider on each side (nine values each)
WIDE_C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4]
WIDE_RIDGE_GRID = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5]
DENSE_MIN_DENSITY = 0.05  # below this a sparse product is cheaper than a dense one
DENSE_MAX_CELLS = 2.5e8   # at most 1 GB (float32) per design matrix, so three workers fit in 16 GB
LASSO_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
# v6: L2 logistic fits run to convergence (see the module docstring); v1-v5 used scikit-learn's default 1e-4
WIDE_LOGISTIC_TOL = 1e-6
WIDE_LOGISTIC_MAX_ITER = 20_000  # 5,000 until 13 Dec 2026: it stopped covertype fits at C = 1e4 short of the optimum

L1_RATIO = {"l2": 0.0, "l1": 1.0, "en": 0.5}


def linear_head(task: str, penalty: str, strength: float, seed: int = 0, class_weight=None, wide: bool = False):
    """``penalty`` in {l2, l1, en}; ``strength`` is C (clf) or alpha (reg).

    ``class_weight`` (classification only): None, "balanced" (each class weighted by n / (n_classes * n_c),
    so every class carries the same total weight in the loss) or a {class: weight} dict. ``wide`` (v6): L2 logistic
    fits use the convergence tolerance of the v6 protocol.
    """
    if task == "classification":
        if penalty == "l2":
            tol, iters = (WIDE_LOGISTIC_TOL, WIDE_LOGISTIC_MAX_ITER) if wide else (1e-4, 500)
            return LogisticRegression(C=strength, l1_ratio=0.0, solver="lbfgs", max_iter=iters, tol=tol,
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


def default_grid(task: str, penalty: str, wide: bool = False) -> list[float]:
    """The penalty grid of a read-out. ``wide`` (v6) is two decades wider on each side; it exists for L2 only."""
    if task == "classification":
        return WIDE_C_GRID if wide and penalty == "l2" else C_GRID
    if penalty == "l2":
        return WIDE_RIDGE_GRID if wide else RIDGE_GRID
    return LASSO_GRID


def as_dense_if_cheap(X, task: str):
    """A sparse design as a dense array when that is both faster and affordable, else unchanged.

    Logistic fits keep float32 (lbfgs takes the same steps as on the sparse float32 matrix); ridge fits get float64,
    because a Cholesky solve in float32 is unreliable on a code with thousands of correlated columns and a tiny
    penalty. Large designs stay sparse (``DENSE_MAX_CELLS``) to bound memory.
    """
    import scipy.sparse as sp

    if not sp.issparse(X):
        return X
    n, p = X.shape
    if X.nnz < DENSE_MIN_DENSITY * n * p or n * p > DENSE_MAX_CELLS:
        return X
    return X.toarray().astype(np.float32 if task == "classification" else np.float64, copy=False)


def edge_of(param, grid) -> str | None:
    """'low' or 'high' when a selected value is the first or last of its (sorted) grid, else None."""
    vals = sorted(grid)
    if param == vals[0]:
        return "low"
    if param == vals[-1]:
        return "high"
    return None


@dataclass
class Selected:
    model: Any
    param: Any
    val_score: float
    fit_seconds: float
    n_fits: int


def warm_from(model, prev):
    """Start an lbfgs logistic fit at ``prev``'s solution (same columns, same classes); other models unchanged.

    The objective is strictly convex, so the optimum is the same from any start; a start near it (the neighbouring
    penalty on the path, or the same penalty on a subset of the rows) only saves iterations. Only fits that run to
    convergence (the v6 tolerance) are warm-started: at the v1-v5 tolerance the start would change the answer.
    """
    if (isinstance(model, LogisticRegression) and model.solver == "lbfgs" and model.tol <= WIDE_LOGISTIC_TOL
            and isinstance(prev, LogisticRegression) and hasattr(prev, "coef_")):
        model.set_params(warm_start=True)
        model.coef_, model.intercept_ = prev.coef_.copy(), prev.intercept_.copy()
    return model


def _lbfgs(m) -> bool:
    return isinstance(m, LogisticRegression) and m.solver == "lbfgs" and hasattr(m, "n_iter_")


def iters_of(m) -> tuple[int, int] | None:
    """(iterations, limit) of an lbfgs logistic fit; None for other models."""
    return (int(np.max(m.n_iter_)), int(m.max_iter)) if _lbfgs(m) else None


def record_path(model, path: list) -> None:
    """Attach the validation path's lbfgs iterations (``iters_of`` of each fit) to the refit ``model``.

    A path fit stopped by the iteration limit can lose the selection for its penalty without leaving a trace in the
    final model, so the audit (``solver_info``) counts the path's fits at the limit as well as the refit's.
    """
    its = [t for t in path if t is not None]
    m = getattr(model, "head", model)
    if its and _lbfgs(m):
        m.path_n_iter_max_ = max(i for i, _ in its)
        m.path_n_capped_ = sum(i >= lim for i, lim in its)


def solver_info(model) -> dict:
    """The final lbfgs fit's iterations, limit and tolerance, and (when recorded) the validation path's largest
    iteration count and number of fits at the limit, for the convergence audit; {} for other models."""
    m = getattr(model, "head", model)
    if not _lbfgs(m):
        return {}
    info = {"n_iter": int(np.max(m.n_iter_)), "max_iter": int(m.max_iter), "solver_tol": float(m.tol)}
    if hasattr(m, "path_n_capped_"):
        info.update(path_n_iter_max=int(m.path_n_iter_max_), path_n_capped=int(m.path_n_capped_))
    return info


def inner_split(y, task: str, seed: int, val_frac: float = 0.2):
    """The inner fit/validation split every method selects on (stratified for classification when possible)."""
    strat = y if task == "classification" else None
    idx = np.arange(len(y))
    try:
        return train_test_split(idx, test_size=val_frac, random_state=seed + 991, stratify=strat)
    except ValueError:  # a class too rare to stratify (tiny labelled sets)
        return train_test_split(idx, test_size=val_frac, random_state=seed + 991)


class RidgeFit:
    """A fitted ridge regression (coefficients and unpenalised intercept), as returned by the ridge path."""

    def __init__(self, coef, intercept):
        self.coef_, self.intercept_ = coef, float(intercept)

    def predict(self, X):
        return np.asarray(X @ self.coef_).ravel() + self.intercept_


def _moments(F, rows, y, chunk: int = 8192):
    """F[rows]^T F[rows], the column sums and F[rows]^T y in float64, from dense chunks of rows (F may be sparse)."""
    import scipy.sparse as sp

    rows = np.arange(F.shape[0]) if rows is None else np.asarray(rows)
    p = F.shape[1]
    G, s, b = np.zeros((p, p)), np.zeros(p), np.zeros(p)
    for a in range(0, len(rows), chunk):
        r = rows[a:a + chunk]
        B = F[r]
        B = (B.toarray() if sp.issparse(B) else np.asarray(B)).astype(np.float64)
        G += B.T @ B
        s += B.sum(axis=0)
        b += B.T @ y[r]
    return G, s, b, len(rows)


def _centred(F, rows, y):
    G, s, b, n = _moments(F, rows, y)
    m = s / n
    ybar = float(np.mean(y if rows is None else y[rows]))
    return G - n * np.outer(m, m), b - n * m * ybar, m, ybar


def _rows_times(F, rows, M, m, chunk: int = 8192):
    """(F[rows] - m) @ M in float64, chunk by chunk."""
    import scipy.sparse as sp

    out = []
    for a in range(0, len(rows), chunk):
        B = F[rows[a:a + chunk]]
        B = (B.toarray() if sp.issparse(B) else np.asarray(B)).astype(np.float64)
        out.append((B - m) @ M)
    return np.vstack(out)


def ridge_val_scores(F, y, fit_idx, val_idx, alphas) -> list[float]:
    """Validation R^2 of ridge with an unpenalised intercept, for every alpha, from one eigendecomposition.

    The same estimator as scikit-learn's ``Ridge(alpha, fit_intercept=True)``: centre on the fit rows, then
    w(alpha) = V diag(1 / (lambda + alpha)) V^T Fc^T yc for the eigenpairs (lambda, V) of Fc^T Fc.
    """
    from sklearn.metrics import r2_score

    Gc, bc, m, ybar = _centred(F, fit_idx, y)
    lam, V = np.linalg.eigh(Gc)
    lam = np.maximum(lam, 0.0)
    z = V.T @ bc
    P = _rows_times(F, np.asarray(val_idx), V, m)
    return [float(r2_score(y[val_idx], P @ (z / (lam + a)) + ybar)) for a in alphas]


def fit_ridge(F, y, alpha: float) -> RidgeFit:
    """Ridge with an unpenalised intercept on all rows (a Cholesky solve of the centred normal equations)."""
    from scipy.linalg import solve

    Gc, bc, m, ybar = _centred(F, None, y)
    w = solve(Gc + alpha * np.eye(len(bc)), bc, assume_a="pos")
    return RidgeFit(w, ybar - float(m @ w))


def select_ridge_path(F, y, grid, seed: int, val_frac: float = 0.2) -> Selected:
    """The selection protocol for ridge regression (v6): the whole penalty path from one eigendecomposition of the
    fit split's Gram matrix, the winner refit on the whole training split. Same models as ``select_and_fit`` with
    ``Ridge``; far cheaper on wide codes, and no dense copy of a large sparse code is needed."""
    t0 = time.perf_counter()
    fit_idx, val_idx = inner_split(y, "regression", seed, val_frac)
    scores = ridge_val_scores(F, y, fit_idx, val_idx, grid)
    i = int(np.argmax(scores))  # the first of tied values, as select_and_fit
    model = fit_ridge(F, y, grid[i])
    return Selected(model, grid[i], scores[i], time.perf_counter() - t0, len(grid) + 1)


def select_and_fit(
    make: Callable[[Any], Any], grid: list, X, y, task: str, seed: int,
    val_frac: float = 0.2, transform: Callable | None = None, metric: str | None = None, densify: bool = False,
    tiebreak: bool = False,
) -> Selected:
    """Grid-search ``make(param)`` on a validation split, refit best on all of (X, y).

    ``densify`` (the v6 protocol) fits on a dense copy of a sparse design when that is cheap; it changes the speed,
    not the model (up to floating-point rounding). ``tiebreak`` (v6, classification): candidates tied on the primary
    score are ranked by validation log-loss, a proper scoring rule. Without it the first (most penalised) of the tied
    values wins, which on small validation sets picks penalties so strong that probabilities are nearly uniform.
    """
    if densify:
        X = as_dense_if_cheap(X, task)
    strat = y if task == "classification" else None
    idx = np.arange(len(y))
    try:
        fit_idx, val_idx = train_test_split(idx, test_size=val_frac, random_state=seed + 991, stratify=strat)
    except ValueError:  # a class too rare to stratify (tiny labelled sets)
        fit_idx, val_idx = train_test_split(idx, test_size=val_frac, random_state=seed + 991)
    t0 = time.perf_counter()
    best = (-np.inf, grid[0])  # if every candidate scores -inf (one-class AUC fold), keep the first
    best_ll = np.inf
    use_ll = tiebreak and task == "classification"
    prev = best_model = None
    path = []
    Xf = X[fit_idx]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for p in grid:  # converged logistic fits start from the previous penalty's solution (``warm_from``)
            m = warm_from(make(p), prev).fit(Xf, y[fit_idx])
            prev = m
            path.append(iters_of(m))
            s = primary_score(task, y[val_idx], m, X[val_idx], metric)
            ll = _val_log_loss(m, X[val_idx], y[val_idx]) if use_ll else np.inf
            better = (s > best[0] + 1e-12 or (abs(s - best[0]) <= 1e-12 and ll < best_ll)) if use_ll else s > best[0]
            if better:
                best, best_ll, best_model = (s, p), ll, m
        del Xf
        model = warm_from(make(best[1]), best_model).fit(X, y)
    record_path(model, path)
    return Selected(model, best[1], float(best[0]), time.perf_counter() - t0, len(grid) + 1)


def _val_log_loss(model, X, y) -> float:
    """Validation log-loss for tie-breaking (inf when the model has no probabilities)."""
    from sklearn.metrics import log_loss

    try:
        P = model.predict_proba(X)
        return float(log_loss(y, P, labels=getattr(model, "classes_", np.arange(P.shape[1]))))
    except Exception:  # noqa: BLE001
        return float("inf")


def clone_factory(estimator):
    return lambda p: clone(estimator).set_params(**p)
