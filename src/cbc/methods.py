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
from .encoders import gated_block, onehot  # noqa: F401 - gated_block re-exported
from .heads import coef_attribution, default_grid, linear_head, select_and_fit  # noqa: F401
from .metrics import full_metrics
from .stack import ClusterStackFeaturizer, resolve_bank

SCF_METHODS = ["scf_l2", "scf_l1", "scf_raw_l2", "scf_local_l2"]
BASELINES = ["linear_l2", "linear_l1", "kmeans_l2", "rff_l2", "knn", "rf", "hgb"]
# Added in v2 (run as the benchmark's "extra" part, so v1 results are reused rather than recomputed):
# an RBF-kernel SVM, a linear SVM on the stacked code (= an SVM with the co-association kernel), and an MLP.
EXTRA_METHODS = ["svm_rbf", "scf_svm", "mlp"]
# Added in v4, each as its own benchmark part so earlier results stay valid:
#   rsc     random triangle codes (triangle codes around random training points; no clustering is fitted) and a
#           Nystrom-RBF control on the same space with the same width
#   modern  pre-tuned modern tabular learners (pytabkit): CatBoost, RealMLP and TabM, at their published defaults
#   tabpfn  TabPFN, a pre-trained tabular foundation model (needs licensed weights; see scripts/fetch_tabpfn_weights.py)
RSC_METHODS = ["rsc_l2", "rsc_local_l2", "nystrom_l2"]
#   controls  learned triangle codes (LTC: the same 2,720 triangle columns around full-Lloyd k-means centres, four
#             restarts per k) and linear L2 on the 64-d PCA space the codes are built in
CONTROL_METHODS = ["kmtri_l2", "linear_pca_l2"]
MODERN_METHODS = ["catboost", "realmlp", "tabm"]
TABPFN_METHODS = ["tabpfn"]
ALL_METHODS = SCF_METHODS + BASELINES + EXTRA_METHODS + RSC_METHODS + CONTROL_METHODS + MODERN_METHODS + TABPFN_METHODS
SVM_MAX_N = 10_000  # kernel SVMs are O(n^2) memory, O(n^2..n^3) time: larger training sets are subsampled

PRETTY = {
    "scf_l2": "SCF + L2",
    "scf_l1": "SCF + L1",
    "scf_raw_l2": "SCF+raw + L2",
    "scf_local_l2": "SCF-local + L2",
    "linear_l2": "Linear L2",
    "linear_l1": "Linear L1",
    "kmeans_l2": "k-means(512) + L2",
    "rff_l2": "RFF + L2",
    "kmtri_l2": "LTC + L2",
    "linear_pca_l2": "Linear (PCA) L2",
    "knn": "kNN",
    "rf": "Random forest",
    "hgb": "Grad. boosting",
    "svm_rbf": "RBF SVM",
    "scf_svm": "SCF + lin. SVM",
    "mlp": "MLP",
    "rsc_l2": "RTC + L2",
    "rsc_local_l2": "RTC-local + L2",
    "nystrom_l2": "Nyström + L2",
    "catboost": "CatBoost",
    "realmlp": "RealMLP",
    "tabm": "TabM",
    "tabpfn": "TabPFN",
}
TABPFN_MAX_N = 10_000  # TabPFN's in-context training set is capped like the SVM's (its cost grows with n^2)
TABPFN_MAX_CLASSES = 10


class FeatureCache:
    """Per-(dataset, seed) cache so all SCF heads reuse one featurizer."""

    def __init__(self, bank=None, pca_dim=64):
        self.bank, self.pca_dim, self.store = bank, pca_dim, {}

    def scf(self, split: Split, seed: int, include_raw=False, bank=None):
        """include_raw: False | True (append x) | "local" (append x and cluster-gated x).

        ``bank`` overrides the cache's bank (e.g. "random-triangle" for RTC); each bank is cached separately.
        """
        bank = self.bank if bank is None else bank
        name = bank if isinstance(bank, str) or bank is None else "custom"
        base, key = ("scf", name, False), ("scf", name, include_raw)
        if base not in self.store:
            t = time.perf_counter()
            f = ClusterStackFeaturizer(resolve_bank(bank), pca_dim=self.pca_dim, random_state=seed).fit(split.X_train)
            fit_s = time.perf_counter() - t
            Ftr, Fte = f.transform(split.X_train), f.transform(split.X_test)
            self.store[base] = (f, Ftr, Fte, fit_s, list(f.groups_))
        if key not in self.store:
            import scipy.sparse as sp

            f, Ftr, Fte, fit_s, groups = self.store[base]
            raw = lambda X: sp.csr_matrix(X / 3.0)
            d = split.X_train.shape[1]
            g2 = groups + [{"family": "raw", "k": 0, "tag": "raw", "start": Ftr.shape[1], "stop": Ftr.shape[1] + d}]
            Atr, Ate = [Ftr, raw(split.X_train)], [Fte, raw(split.X_test)]
            if include_raw == "local":
                Atr, Ate, g2 = _add_gated(f, Ftr, Fte, split, Atr, Ate, g2)
            self.store[key] = (f, sp.hstack(Atr, format="csr"), sp.hstack(Ate, format="csr"), fit_s, g2)
        return self.store[key]


def _add_gated(f, Ftr, Fte, split, Atr, Ate, groups, gate_k=32):
    """SCF-local: gate the clustering-space coordinates by a coarse cell.

    The gate is the k-means partition nearest ``gate_k`` cells; for a random triangle code (no k-means), the Voronoi
    cells of its random centres at that size (the argmax of a triangle code is the nearest centre).
    """
    km = [g for g in groups if g["family"] == "kmeans"] or [g for g in groups if g["family"] == "random-voronoi-tri"]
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
    m = full_metrics(split.task, split.y_test, sel.model, X_test, split.y_std, split.metric)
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
                             Ftr, ytr, task, seed, metric=split.metric)
        attrib = coef_attribution(sel.model, groups)
        return _row(split, sel, {"_Xte": Fte, "attribution": attrib, "n_blocks": len(groups),
                                 "family_seconds": f.fit_seconds_}, fit_s, Ftr.shape[1])

    if name in ("linear_l2", "linear_l1"):
        pen = name.split("_")[1]
        sel = select_and_fit(lambda p: linear_head(task, pen, p, seed), default_grid(task, pen), Xtr, ytr, task, seed, metric=split.metric)
        return _row(split, sel, {"_Xte": Xte}, 0.0, Xtr.shape[1])

    if name == "kmeans_l2":
        t = time.perf_counter()
        k = int(min(512, max(2, len(ytr) // 4)))
        Z = cache.scf(split, seed)[0]._space  # same PCA space as SCF
        km = (MiniBatchKMeans(k, batch_size=4096, n_init=3, random_state=seed) if len(ytr) > 20_000
              else KMeans(k, n_init=1, random_state=seed)).fit(Z(Xtr))
        Ftr, Fte = onehot(km.predict(Z(Xtr)), k), onehot(km.predict(Z(Xte)), k)
        fs = time.perf_counter() - t
        sel = select_and_fit(lambda p: linear_head(task, "l2", p, seed), default_grid(task, "l2"), Ftr, ytr, task, seed, metric=split.metric)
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

        sel = select_and_fit(make, grid, Xtr, ytr, task, seed, metric=split.metric)
        return _row(split, sel, {"_Xte": Xte}, 0.0, D)

    if name == "knn":
        grid = [1, 5, 15, 45]
        K = KNeighborsClassifier if clf else KNeighborsRegressor
        sel = select_and_fit(lambda k: K(n_neighbors=min(k, len(ytr) // 2), weights="distance"), grid, Xtr, ytr, task, seed, metric=split.metric)
        return _row(split, sel, {"_Xte": Xte}, 0.0, Xtr.shape[1])

    if name == "rf":
        R = RandomForestClassifier if clf else RandomForestRegressor
        sel = select_and_fit(lambda p: R(n_estimators=300, max_features="sqrt" if clf else 0.33,
                                         min_samples_leaf=p, n_jobs=rf_jobs, random_state=seed),
                             [1, 5], Xtr, ytr, task, seed, metric=split.metric)
        return _row(split, sel, {"_Xte": Xte}, 0.0, Xtr.shape[1])

    if name == "hgb":
        H = HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor
        sel = select_and_fit(lambda p: H(learning_rate=p, max_iter=500, early_stopping=len(ytr) >= 3000,
                                         validation_fraction=0.1, random_state=seed),
                             [0.05, 0.2], Xtr, ytr, task, seed, metric=split.metric)
        return _row(split, sel, {"_Xte": Xte}, 0.0, Xtr.shape[1])

    if name == "svm_rbf":
        # exact RBF kernel at RFF's three bandwidths. The C grid is wider than RFF's and training is capped at
        # SVM_MAX_N rows (kernel cost), so an RFF-vs-SVM gap also reflects regularisation range and sample size.
        from sklearn.svm import SVC, SVR

        idx = _cap(ytr, SVM_MAX_N, seed, clf)
        d = Xtr.shape[1]
        grid = [(g, c) for g in (0.25 / d, 1.0 / d, 4.0 / d) for c in (1.0, 10.0, 100.0)]
        make = (lambda p: SVC(C=p[1], gamma=p[0], cache_size=1000)) if clf else \
               (lambda p: SVR(C=p[1], gamma=p[0], epsilon=0.1, cache_size=1000))
        sel = select_and_fit(make, grid, Xtr[idx], ytr[idx], task, seed, metric=split.metric)
        return _row(split, sel, {"_Xte": Xte, "fit_n": int(len(idx))}, 0.0, d)

    if name == "scf_svm":
        # hinge-loss read-out of the stacked code: an SVM whose kernel is the co-association count
        from sklearn.svm import LinearSVC, LinearSVR

        f, Ftr, Fte, fit_s, groups = cache.scf(split, seed)
        make = (lambda c: LinearSVC(C=c, max_iter=3000, tol=1e-3, random_state=seed)) if clf else \
               (lambda c: LinearSVR(C=c, epsilon=0.0, max_iter=3000, tol=1e-3, random_state=seed))
        sel = select_and_fit(make, [0.001, 0.01, 0.1, 1.0, 10.0], Ftr, ytr, task, seed, metric=split.metric)
        return _row(split, sel, {"_Xte": Fte}, fit_s, Ftr.shape[1])

    if name == "mlp":
        # a supervised feature learner with a linear output layer: the learned-representation counterpart
        from sklearn.neural_network import MLPClassifier, MLPRegressor

        N = MLPClassifier if clf else MLPRegressor
        grid = [(h, a) for h in ((256,), (256, 256)) for a in (1e-4, 1e-2)]
        sel = select_and_fit(lambda p: N(hidden_layer_sizes=p[0], alpha=p[1], batch_size=256, learning_rate_init=1e-3,
                                         max_iter=200, early_stopping=len(ytr) >= 500, n_iter_no_change=10,
                                         random_state=seed),
                             grid, Xtr, ytr, task, seed, metric=split.metric)
        return _row(split, sel, {"_Xte": Xte}, 0.0, Xtr.shape[1])

    if name == "kmtri_l2":
        f, Ftr, Fte, fit_s, groups = cache.scf(split, seed, bank="learned-triangle")
        sel = select_and_fit(lambda p: linear_head(task, "l2", p, seed), default_grid(task, "l2"),
                             Ftr, ytr, task, seed, metric=split.metric)
        return _row(split, sel, {"_Xte": Fte}, fit_s, Ftr.shape[1])

    if name == "linear_pca_l2":
        # the space every code is built in (standardised, PCA to 64 dims when wider): does the PCA alone lose signal?
        f = ClusterStackFeaturizer({}, pca_dim=cache.pca_dim, random_state=seed).fit(Xtr)
        Ztr, Zte = f._space(Xtr), f._space(Xte)
        sel = select_and_fit(lambda p: linear_head(task, "l2", p, seed), default_grid(task, "l2"), Ztr, ytr, task, seed,
                             metric=split.metric)
        return _row(split, sel, {"_Xte": Zte}, 0.0, Ztr.shape[1])

    if name in ("rsc_l2", "rsc_local_l2"):
        mode = "local" if name == "rsc_local_l2" else False
        f, Ftr, Fte, fit_s, groups = cache.scf(split, seed, include_raw=mode, bank="random-triangle")
        sel = select_and_fit(lambda p: linear_head(task, "l2", p, seed), default_grid(task, "l2"),
                             Ftr, ytr, task, seed, metric=split.metric)
        return _row(split, sel, {"_Xte": Fte, "attribution": coef_attribution(sel.model, groups),
                                 "n_blocks": len(groups)}, fit_s, Ftr.shape[1])

    if name == "nystrom_l2":
        # the classical counterpart of RTC: random landmarks from the training points in the same space, with the
        # Gaussian kernel instead of the triangle code, at the same width; bandwidth tuned jointly with C/alpha
        f, Ftr, _, _, _ = cache.scf(split, seed, bank="random-triangle")
        Z = f._space
        Ztr, Zte = Z(Xtr), Z(Xte)
        D, d = min(Ftr.shape[1], len(ytr)), Ztr.shape[1]
        grid = [(g, c) for g in (0.25 / d, 1.0 / d, 4.0 / d) for c in default_grid(task, "l2")[1:4]]
        sel = select_and_fit(lambda p: _NystromModel(task, p[0], p[1], D, seed), grid, Ztr, ytr, task, seed,
                             metric=split.metric)
        return _row(split, sel, {"_Xte": Zte}, 0.0, D)

    if name in MODERN_METHODS:
        # pre-tuned defaults (no grid search, as their authors recommend); each holds out 20% of the *training*
        # split internally for early stopping, so the test split stays untouched
        import pytabkit

        cls = {"catboost": "CatBoost_TD", "realmlp": "RealMLP_TD", "tabm": "TabM_D"}[name]
        M = getattr(pytabkit, cls + ("_Classifier" if clf else "_Regressor"))
        kw = {"random_state": seed, "n_threads": rf_jobs, "verbosity": 0}
        if name != "catboost":
            kw["device"] = _torch_device()
        sel = _fit_default(lambda: M(**kw), Xtr, ytr)
        return _row(split, sel, {"_Xte": Xte}, 0.0, Xtr.shape[1])

    if name == "tabpfn":
        n_cls = len(np.unique(ytr)) if clf else 0
        if n_cls > TABPFN_MAX_CLASSES:  # outside the model's supported range: reported as missing, not imputed
            return {"score": float("nan"), "metric": split.metric, "skipped": f"{n_cls} classes"}
        from tabpfn import TabPFNClassifier, TabPFNRegressor

        idx = _cap(ytr, TABPFN_MAX_N, seed, clf)
        T = TabPFNClassifier if clf else TabPFNRegressor
        sel = _fit_default(lambda: T(device=_torch_device(), random_state=seed), Xtr[idx], ytr[idx])
        return _row(split, sel, {"_Xte": Xte, "fit_n": int(len(idx))}, 0.0, Xtr.shape[1])

    raise KeyError(name)


def _torch_device() -> str:
    """Apple-silicon GPU when present (CBC_TORCH_DEVICE overrides), else CPU."""
    import os

    if os.environ.get("CBC_TORCH_DEVICE"):
        return os.environ["CBC_TORCH_DEVICE"]
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _fit_default(make, X, y):
    """Fit a pre-tuned model once on the whole training split (no grid, so no outer validation split)."""
    from .heads import Selected

    t = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = make().fit(X, y)
    return Selected(model, "default", float("nan"), time.perf_counter() - t, 1)


def _cap(y, n_max, seed, stratify):
    """Indices of a (stratified) subsample of at most n_max rows."""
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(y))
    if len(y) <= n_max:
        return idx
    try:
        keep, _ = train_test_split(idx, train_size=n_max, random_state=seed + 17, stratify=y if stratify else None)
    except ValueError:
        keep, _ = train_test_split(idx, train_size=n_max, random_state=seed + 17)
    return np.sort(keep)


class _NystromModel:
    """Nystroem (RBF, uniformly sampled landmarks) + linear head as one estimator."""

    def __init__(self, task, gamma, c, D, seed):
        self.task, self.gamma, self.c, self.D, self.seed = task, gamma, c, D, seed

    def fit(self, X, y):
        from sklearn.kernel_approximation import Nystroem

        self.map = Nystroem(kernel="rbf", gamma=self.gamma, n_components=min(self.D, len(X)), random_state=self.seed).fit(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.head = linear_head(self.task, "l2", self.c, self.seed).fit(self.map.transform(X).astype(np.float32), y)
        return self

    def predict(self, X):
        return self.head.predict(self.map.transform(X).astype(np.float32))

    def predict_proba(self, X):
        return self.head.predict_proba(self.map.transform(X).astype(np.float32))

    @property
    def classes_(self):
        return self.head.classes_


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
