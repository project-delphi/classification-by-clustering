"""All methods compared in the paper behind one interface.

``run_method(name, split, seed, cache)`` returns a result row (metrics,
selected hyper-parameter, timings, and for SCF heads the coefficient
attribution per cluster block). ``cache`` lets SCF heads share one featurizer.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.kernel_approximation import RBFSampler
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from .data import Split
from .encoders import onehot
from .heads import default_grid, linear_head, select_and_fit
from .metrics import full_metrics
from .stack import ClusterStackFeaturizer

SCF_METHODS = ["scf_l2", "scf_l1", "scf_raw_l2", "scf_local_l2"]
BASELINES = ["linear_l2", "linear_l1", "kmeans_l2", "rff_l2", "knn", "rf", "hgb"]
ALL_METHODS = SCF_METHODS + BASELINES

PRETTY = {
    "scf_l2": "SCF + L2",
    "scf_l1": "SCF + L1",
    "scf_raw_l2": "SCF+raw + L2",
    "scf_local_l2": "SCF-local + L2",
    "linear_l2": "Linear L2",
    "linear_l1": "Linear L1",
    "kmeans_l2": "k-means(512) + L2",
    "rff_l2": "RFF + L2",
    "knn": "kNN",
    "rf": "Random forest",
    "hgb": "Grad. boosting",
}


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


class FeatureCache:
    """Per-(dataset, seed) cache so all SCF heads reuse one featurizer."""

    def __init__(self, bank=None, pca_dim=64):
        self.bank, self.pca_dim, self.store = bank, pca_dim, {}

    def scf(self, split: Split, seed: int, include_raw=False):
        """include_raw: False | True (append x) | "local" (append x and cluster-gated x)."""
        key = ("scf", include_raw)
        if ("scf", False) not in self.store:
            t = time.perf_counter()
            f = ClusterStackFeaturizer(self.bank, pca_dim=self.pca_dim, random_state=seed).fit(split.X_train)
            fit_s = time.perf_counter() - t
            Ftr, Fte = f.transform(split.X_train), f.transform(split.X_test)
            self.store[("scf", False)] = (f, Ftr, Fte, fit_s, list(f.groups_))
        if key not in self.store:
            import scipy.sparse as sp

            f, Ftr, Fte, fit_s, groups = self.store[("scf", False)]
            raw = lambda X: sp.csr_matrix(X / 3.0)
            d = split.X_train.shape[1]
            g2 = groups + [{"family": "raw", "k": 0, "tag": "raw", "start": Ftr.shape[1], "stop": Ftr.shape[1] + d}]
            Atr, Ate = [Ftr, raw(split.X_train)], [Fte, raw(split.X_test)]
            if include_raw == "local":
                Atr, Ate, g2 = _add_gated(f, Ftr, Fte, split, Atr, Ate, g2)
            self.store[key] = (f, sp.hstack(Atr, format="csr"), sp.hstack(Ate, format="csr"), fit_s, g2)
        return self.store[key]


def gated_block(labels: np.ndarray, k: int, Z: np.ndarray):
    """Row-wise Kronecker  onehot(c(x)) (x) z : a separate linear model per cell."""
    import scipy.sparse as sp

    n, d = Z.shape
    rows = np.repeat(np.arange(n), d)
    cols = (labels[:, None] * d + np.arange(d)[None, :]).ravel()
    return sp.csr_matrix((Z.ravel() / 3.0, (rows, cols)), shape=(n, k * d), dtype=np.float32)


def _add_gated(f, Ftr, Fte, split, Atr, Ate, groups, gate_k=32):
    """SCF-local: gate the clustering-space coordinates by a coarse k-means cell."""
    km = [g for g in groups if g["family"] == "kmeans"]
    g = min(km, key=lambda g: abs(g["k"] - gate_k))
    k = g["stop"] - g["start"]
    lab = lambda F: np.asarray(F[:, g["start"]:g["stop"]].argmax(axis=1)).ravel()
    Gtr = gated_block(lab(Ftr), k, f._space(split.X_train))
    Gte = gated_block(lab(Fte), k, f._space(split.X_test))
    start = sum(a.shape[1] for a in Atr)
    groups = groups + [{"family": "gated", "k": k, "tag": f"gated:k={k}", "start": start, "stop": start + Gtr.shape[1]}]
    return Atr + [Gtr], Ate + [Gte], groups


def _row(split, sel, extra=None, feat_seconds=0.0, n_features=None):
    t = time.perf_counter()
    X_test = extra.pop("_Xte") if extra and "_Xte" in extra else None
    m = full_metrics(split.task, split.y_test, sel.model, X_test, split.y_std)
    row = {**m, "param": sel.param, "val_score": sel.val_score,
           "fit_seconds": sel.fit_seconds + feat_seconds, "head_seconds": sel.fit_seconds,
           "feat_seconds": feat_seconds, "predict_seconds": time.perf_counter() - t,
           "n_features": n_features}
    if extra:
        row.update(extra)
    return row


def run_method(name: str, split: Split, seed: int, cache: FeatureCache, rf_jobs: int = 2) -> dict:
    task = split.task
    Xtr, ytr, Xte = split.X_train, split.y_train, split.X_test
    clf = task == "classification"

    if name in SCF_METHODS:
        penalty = name.split("_")[-1]
        mode = {"scf_raw_l2": True, "scf_local_l2": "local"}.get(name, False)
        f, Ftr, Fte, fit_s, groups = cache.scf(split, seed, include_raw=mode)
        sel = select_and_fit(lambda p: linear_head(task, penalty, p, seed), default_grid(task, penalty),
                             Ftr, ytr, task, seed)
        attrib = coef_attribution(sel.model, groups)
        return _row(split, sel, {"_Xte": Fte, "attribution": attrib, "n_blocks": len(groups),
                                 "family_seconds": f.fit_seconds_}, fit_s, Ftr.shape[1])

    if name in ("linear_l2", "linear_l1"):
        pen = name.split("_")[1]
        sel = select_and_fit(lambda p: linear_head(task, pen, p, seed), default_grid(task, pen), Xtr, ytr, task, seed)
        return _row(split, sel, {"_Xte": Xte}, 0.0, Xtr.shape[1])

    if name == "kmeans_l2":
        t = time.perf_counter()
        k = int(min(512, max(2, len(ytr) // 4)))
        Z = cache.scf(split, seed)[0]._space  # same PCA space as SCF
        km = (MiniBatchKMeans(k, batch_size=4096, n_init=3, random_state=seed) if len(ytr) > 20_000
              else KMeans(k, n_init=1, random_state=seed)).fit(Z(Xtr))
        Ftr, Fte = onehot(km.predict(Z(Xtr)), k), onehot(km.predict(Z(Xte)), k)
        fs = time.perf_counter() - t
        sel = select_and_fit(lambda p: linear_head(task, "l2", p, seed), default_grid(task, "l2"), Ftr, ytr, task, seed)
        return _row(split, sel, {"_Xte": Fte}, fs, k)

    if name == "rff_l2":
        # equal feature budget to SCF, RBF bandwidth tuned jointly with C/alpha
        D = cache.scf(split, seed)[1].shape[1]
        d = Xtr.shape[1]
        grid = [(g, c) for g in (0.25 / d, 1.0 / d, 4.0 / d) for c in default_grid(task, "l2")[1:4]]
        feats = {}

        def make(p):
            g, c = p
            return _RFFModel(task, g, c, D, seed, feats)

        sel = select_and_fit(make, grid, Xtr, ytr, task, seed)
        return _row(split, sel, {"_Xte": Xte}, 0.0, D)

    if name == "knn":
        grid = [1, 5, 15, 45]
        K = KNeighborsClassifier if clf else KNeighborsRegressor
        sel = select_and_fit(lambda k: K(n_neighbors=min(k, len(ytr) // 2), weights="distance"), grid, Xtr, ytr, task, seed)
        return _row(split, sel, {"_Xte": Xte}, 0.0, Xtr.shape[1])

    if name == "rf":
        R = RandomForestClassifier if clf else RandomForestRegressor
        sel = select_and_fit(lambda p: R(n_estimators=300, max_features="sqrt" if clf else 0.33,
                                         min_samples_leaf=p, n_jobs=rf_jobs, random_state=seed),
                             [1, 5], Xtr, ytr, task, seed)
        return _row(split, sel, {"_Xte": Xte}, 0.0, Xtr.shape[1])

    if name == "hgb":
        H = HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor
        sel = select_and_fit(lambda p: H(learning_rate=p, max_iter=500, early_stopping=len(ytr) >= 3000,
                                         validation_fraction=0.1, random_state=seed),
                             [0.05, 0.2], Xtr, ytr, task, seed)
        return _row(split, sel, {"_Xte": Xte}, 0.0, Xtr.shape[1])

    raise KeyError(name)


class _RFFModel:
    """RBFSampler + linear head as one estimator (features memoised per gamma)."""

    def __init__(self, task, gamma, c, D, seed, memo):
        self.task, self.gamma, self.c, self.D, self.seed, self.memo = task, gamma, c, D, seed, memo

    def _phi(self, X):
        return self.rbf.transform(X).astype(np.float32)

    def fit(self, X, y):
        self.rbf = RBFSampler(gamma=self.gamma, n_components=self.D, random_state=self.seed).fit(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.head = linear_head(self.task, "l2", self.c, self.seed).fit(self._phi(X), y)
        return self

    def predict(self, X):
        return self.head.predict(self._phi(X))

    def predict_proba(self, X):
        return self.head.predict_proba(self._phi(X))
