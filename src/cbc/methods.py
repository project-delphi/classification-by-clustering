"""All methods compared in the paper behind one interface.

``run_method(name, split, seed, cache)`` returns a result row (metrics,
selected hyper-parameter, timings, and for SCF heads the coefficient
attribution per cluster block). ``cache`` lets SCF heads share one featurizer.
"""

from __future__ import annotations

import os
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
from .heads import (  # noqa: F401
    DENSE_MAX_CELLS,
    Selected,
    _val_log_loss,
    coef_attribution,
    default_grid,
    fit_ridge,
    inner_split,
    iters_of,
    linear_head,
    record_path,
    ridge_val_scores,
    select_and_fit,
    select_ridge_path,
    solver_info,
    warm_from,
)
from .metrics import full_metrics, primary_score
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
#   tabpfn  TabPFN v2, a pre-trained tabular foundation model (open weights, downloaded on first use)
RSC_METHODS = ["rsc_l2", "rsc_local_l2", "nystrom_l2"]
#   controls  learned triangle codes (LTC: the same 2,720 triangle columns around full-Lloyd k-means centres, four
#             restarts per k) and linear L2 on the 64-d PCA space the codes are built in
CONTROL_METHODS = ["kmtri_l2", "linear_pca_l2"]
MODERN_METHODS = ["catboost", "realmlp", "tabm"]
TABPFN_METHODS = ["tabpfn"]
# v6 (review): the scaling controls for RTC vs LTC. Both replace the per-block division by the training maximum:
#   _std  every column divided by its training standard deviation
#   _fro  every block scaled to unit mean squared row norm on the training split (equal share of the kernel's trace)
SCALING_METHODS = ["rsc_l2_std", "rsc_l2_fro", "kmtri_l2_std", "kmtri_l2_fro"]
TABICL_METHODS = ["tabicl"]
ALL_METHODS = (SCF_METHODS + BASELINES + EXTRA_METHODS + RSC_METHODS + CONTROL_METHODS + MODERN_METHODS
               + TABPFN_METHODS + SCALING_METHODS + TABICL_METHODS)
# v6: data-scaled bandwidths. gamma = m / (median squared distance between training points), m spanning 3.6 decades
BANDWIDTH_MULTS = [1 / 64, 1 / 16, 1 / 4, 1.0, 4.0, 16.0, 64.0]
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
    "tabpfn": "TabPFN v2",
    "rsc_l2_std": "RTC + L2 (col. std.)",
    "rsc_l2_fro": "RTC + L2 (block norm)",
    "kmtri_l2_std": "LTC + L2 (col. std.)",
    "kmtri_l2_fro": "LTC + L2 (block norm)",
    "tabicl": "TabICL",
}
TABPFN_MAX_N = 10_000  # TabPFN's in-context training set is capped like the SVM's (its cost grows with n^2)
TABPFN_MAX_CLASSES = 10
TABPFN_MAX_FEATURES = 500  # TabPFN v2's supported range (airlines and fashion_mnist are wider: reported as missing)
# TabICL's memory at a 10,000-row context grows with the square of the feature count (attention across a row's
# features). Measured peaks on the 16 GB reference Mac: 7.2 GB at 50 features (miniboone), 11.3 GB at 108 (adult),
# over 13 GB and swapping at 260 (diabetes130). Wider sets (diabetes130, airlines, fashion_mnist) are reported as
# missing: a limit of this machine, not of the model. A skip is saved like any other result, so on a larger machine
# raise this limit and rerun the tabicl part with --force; the paper's numbers use 200.
TABICL_MAX_FEATURES = 200


class FeatureCache:
    """Per-(dataset, seed) cache so all SCF heads reuse one featurizer."""

    def __init__(self, bank=None, pca_dim=64, dense=False):
        """``dense`` (v6): keep the triangle banks' codes (about half non-zero) as dense float32 arrays when they fit
        in ``DENSE_MAX_CELLS``, so every read-out on them uses BLAS and no sparse copy is held."""
        self.bank, self.pca_dim, self.store, self.dense = bank, pca_dim, {}, dense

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
            if (self.dense and name in ("random-triangle", "learned-triangle")
                    and Ftr.shape[0] * Ftr.shape[1] <= DENSE_MAX_CELLS):
                Ftr, Fte = Ftr.toarray(), Fte.toarray()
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
            if not isinstance(Ftr, sp.spmatrix | sp.sparray):
                # a dense base code (v6) is not needed again once the widened copy exists: the -local variant runs
                # last in its part, and dropping the base keeps a 100k-row task within about 4 GB
                del self.store[base]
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
           "n_features": n_features, **solver_info(sel.model)}
    if extra:
        row.update(extra)
    return row


def run_method(name: str, split: Split, seed: int, cache: FeatureCache, rf_jobs: int = 2, wide: bool = False) -> dict:
    """One method on one split. ``wide`` selects the v6 protocol: nine-value L2 paths (two decades wider on each side),
    data-scaled bandwidths crossed with the full path, and dense fits where cheap (see :mod:`cbc.heads`)."""
    task = split.task
    Xtr, ytr, Xte = split.X_train, split.y_train, split.X_test
    clf = task == "classification"

    def l2_select(Ftr):
        if wide and not clf:  # the same ridge models, from one eigendecomposition of the fit split's Gram matrix
            return select_ridge_path(Ftr, ytr, default_grid(task, "l2", True), seed)
        return select_and_fit(lambda p: linear_head(task, "l2", p, seed, wide=wide), default_grid(task, "l2", wide),
                              Ftr, ytr, task, seed, metric=split.metric, densify=wide, tiebreak=wide)

    if name in SCF_METHODS:
        penalty = name.split("_")[-1]
        mode = {"scf_raw_l2": True, "scf_local_l2": "local"}.get(name, False)
        f, Ftr, Fte, fit_s, groups = cache.scf(split, seed, include_raw=mode)
        if penalty == "l2":
            sel = l2_select(Ftr)
        else:
            sel = select_and_fit(lambda p: linear_head(task, penalty, p, seed), default_grid(task, penalty),
                                 Ftr, ytr, task, seed, metric=split.metric)
        attrib = coef_attribution(sel.model, groups)
        return _row(split, sel, {"_Xte": Fte, "attribution": attrib, "n_blocks": len(groups),
                                 "family_seconds": f.fit_seconds_}, fit_s, Ftr.shape[1])

    if name in ("linear_l2", "linear_l1"):
        pen = name.split("_")[1]
        sel = (l2_select(Xtr) if pen == "l2" else
               select_and_fit(lambda p: linear_head(task, pen, p, seed), default_grid(task, pen), Xtr, ytr, task, seed,
                              metric=split.metric))
        return _row(split, sel, {"_Xte": Xte}, 0.0, Xtr.shape[1])

    if name == "kmeans_l2":
        t = time.perf_counter()
        k = int(min(512, max(2, len(ytr) // 4)))
        Z = cache.scf(split, seed)[0]._space  # same PCA space as SCF
        km = (MiniBatchKMeans(k, batch_size=4096, n_init=3, random_state=seed) if len(ytr) > 20_000
              else KMeans(k, n_init=1, random_state=seed)).fit(Z(Xtr))
        Ftr, Fte = onehot(km.predict(Z(Xtr)), k), onehot(km.predict(Z(Xte)), k)
        fs = time.perf_counter() - t
        sel = l2_select(Ftr)
        return _row(split, sel, {"_Xte": Fte}, fs, k)

    if name == "rff_l2":
        # equal feature budget to SCF, RBF bandwidth tuned jointly with C/alpha
        D = cache.scf(split, seed)[1].shape[1]
        d = Xtr.shape[1]
        grid = _kernel_grid(task, Xtr, seed, wide, d)
        if wide:
            sel = _select_kernel(task, lambda g, X: RBFSampler(gamma=g, n_components=D, random_state=seed).fit(X),
                                 grid, Xtr, ytr, seed, split.metric)
            return _row(split, sel, {"_Xte": Xte, **_bw_info(sel, grid)}, 0.0, D)
        feats = {}

        def make(p):
            g, c = p
            return _RFFModel(task, g, c, D, seed, feats)

        sel = select_and_fit(make, grid, Xtr, ytr, task, seed, metric=split.metric)
        return _row(split, sel, {"_Xte": Xte, **_bw_info(sel, grid)}, 0.0, D)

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
        sel = l2_select(Ftr)
        return _row(split, sel, {"_Xte": Fte, **_scale_info(f)}, fit_s, Ftr.shape[1])

    if name == "linear_pca_l2":
        # the space every code is built in (standardised, PCA to 64 dims when wider): does the PCA alone lose signal?
        f = ClusterStackFeaturizer({}, pca_dim=cache.pca_dim, random_state=seed).fit(Xtr)
        Ztr, Zte = f._space(Xtr), f._space(Xte)
        sel = l2_select(Ztr)
        return _row(split, sel, {"_Xte": Zte}, 0.0, Ztr.shape[1])

    if name in ("rsc_l2", "rsc_local_l2"):
        mode = "local" if name == "rsc_local_l2" else False
        f, Ftr, Fte, fit_s, groups = cache.scf(split, seed, include_raw=mode, bank="random-triangle")
        sel = l2_select(Ftr)
        return _row(split, sel, {"_Xte": Fte, "attribution": coef_attribution(sel.model, groups),
                                 "n_blocks": len(groups), **_scale_info(f)}, fit_s, Ftr.shape[1])

    if name in SCALING_METHODS:
        # the same code as RTC / LTC with another per-column scale, chosen on the training split only
        bank = "random-triangle" if name.startswith("rsc") else "learned-triangle"
        f, Ftr, Fte, fit_s, groups = cache.scf(split, seed, bank=bank)
        import scipy.sparse as sp

        sc = _rescale(Ftr, groups, name.rsplit("_", 1)[1])
        if sp.issparse(Ftr):
            S = sp.diags(sc)
            Atr, Ate = sp.csr_matrix(Ftr @ S, dtype=np.float32), sp.csr_matrix(Fte @ S, dtype=np.float32)
        else:
            Atr, Ate = (Ftr * sc.astype(np.float32)), (Fte * sc.astype(np.float32))
        sel = l2_select(Atr)
        return _row(split, sel, {"_Xte": Ate}, fit_s, Ftr.shape[1])

    if name == "nystrom_l2":
        # the classical counterpart of RTC: random landmarks from the training points in the same space, with the
        # Gaussian kernel instead of the triangle code, at the same width; bandwidth tuned jointly with C/alpha
        f, Ftr, _, _, _ = cache.scf(split, seed, bank="random-triangle")
        Z = f._space
        Ztr, Zte = Z(Xtr), Z(Xte)
        D, d = min(Ftr.shape[1], len(ytr)), Ztr.shape[1]
        grid = _kernel_grid(task, Ztr, seed, wide, d)
        if wide:
            from sklearn.kernel_approximation import Nystroem

            sel = _select_kernel(task, lambda g, X: Nystroem(kernel="rbf", gamma=g, n_components=min(D, len(X)),
                                                             random_state=seed).fit(X),
                                 grid, Ztr, ytr, seed, split.metric)
            return _row(split, sel, {"_Xte": Zte, **_bw_info(sel, grid)}, 0.0, D)
        sel = select_and_fit(lambda p: _NystromModel(task, p[0], p[1], D, seed), grid, Ztr, ytr, task, seed,
                             metric=split.metric)
        return _row(split, sel, {"_Xte": Zte, **_bw_info(sel, grid)}, 0.0, D)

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

    if name == "tabicl":
        # TabICL [Qu et al. 2025]: an open-weights in-context tabular model (classifier and regressor), at its
        # defaults, with the training set capped like TabPFN's
        if Xtr.shape[1] > TABICL_MAX_FEATURES:  # beyond this machine's memory: reported as missing, not imputed
            return {"score": float("nan"), "metric": split.metric, "skipped": f"{Xtr.shape[1]} features"}
        from tabicl import TabICLClassifier, TabICLRegressor

        idx = _cap(ytr, TABPFN_MAX_N, seed, clf)
        T = TabICLClassifier if clf else TabICLRegressor
        # The usual device (CBC_TORCH_DEVICE, else CUDA, else MPS, else CPU), except that an auto-detected Apple
        # Metal GPU is replaced by the CPU (CBC_TORCH_DEVICE=mps still forces it), and one ensemble member at a time
        # (batch_size=1, not all eight at once). On the Metal GPU of a 16 GB Mac, miniboone's 10,000-row context
        # swapped past a 16 GB footprint for 40 minutes without finishing; on the CPU it takes 11 minutes at a 7 GB
        # peak. Neither choice changes the model: the same predicted labels on breast_cancer and phoneme,
        # probabilities within 1e-6 (2e-3 where mixed precision is on)
        dev = _torch_device()
        if dev == "mps" and not os.environ.get("CBC_TORCH_DEVICE"):
            dev = "cpu"
        sel = _fit_default(lambda: T(device=dev, random_state=seed, batch_size=1), Xtr[idx], ytr[idx])
        sel.model = _ChunkedPredict(sel.model)
        return _row(split, sel, {"_Xte": Xte, "fit_n": int(len(idx))}, 0.0, Xtr.shape[1])

    if name == "tabpfn":
        n_cls = len(np.unique(ytr)) if clf else 0
        if n_cls > TABPFN_MAX_CLASSES:  # outside the model's supported range: reported as missing, not imputed
            return {"score": float("nan"), "metric": split.metric, "skipped": f"{n_cls} classes"}
        if Xtr.shape[1] > TABPFN_MAX_FEATURES:  # likewise
            return {"score": float("nan"), "metric": split.metric, "skipped": f"{Xtr.shape[1]} features"}
        # TabPFN v2 [Hollmann et al. 2025], the version reviewers asked for: its weights download from Prior Labs'
        # public Hugging Face repositories without a licence token (v2.5 and later are gated)
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        from tabpfn.constants import ModelVersion

        idx = _cap(ytr, TABPFN_MAX_N, seed, clf)
        T = TabPFNClassifier if clf else TabPFNRegressor
        sel = _fit_default(lambda: T.create_default_for_version(ModelVersion.V2, device=_torch_device(),
                                                                random_state=seed), Xtr[idx], ytr[idx])
        sel.model = _ChunkedPredict(sel.model)
        return _row(split, sel, {"_Xte": Xte, "fit_n": int(len(idx))}, 0.0, Xtr.shape[1])

    raise KeyError(name)


def _median_sq_dist(X, seed, m=2000) -> float:
    """Median squared Euclidean distance between training points (on at most m of them): the median heuristic."""
    rng = np.random.default_rng(seed + 4242)
    S = X[rng.choice(len(X), min(m, len(X)), replace=False)].astype(np.float64)
    sq = (S * S).sum(1)
    D = np.maximum(sq[:, None] + sq[None, :] - 2.0 * S @ S.T, 0.0)
    v = float(np.median(D[np.triu_indices(len(S), 1)]))
    return v if v > 0 else 1.0


def _kernel_grid(task, X, seed, wide, d):
    """(gamma, penalty) pairs for RFF / Nystrom.

    v5: gamma in {1/4, 1, 4} / d (d = input dimension) crossed with the middle three penalty values.
    v6 (wide): gamma = m / median squared distance (training points only), m in BANDWIDTH_MULTS, crossed with the
    whole nine-value path; 63 fits against RTC's nine, which can only favour the kernel baselines.
    """
    if not wide:
        return [(g, c) for g in (0.25 / d, 1.0 / d, 4.0 / d) for c in default_grid(task, "l2")[1:4]]
    med = _median_sq_dist(X, seed)
    return [(m / med, c) for m in BANDWIDTH_MULTS for c in default_grid(task, "l2", True)]


class _MapModel:
    """A fitted feature map followed by a fitted linear head (what the v6 kernel selection returns)."""

    def __init__(self, fmap, head):
        self.fmap, self.head = fmap, head

    def _phi(self, X):
        return self.fmap.transform(X).astype(np.float32)

    def predict(self, X):
        return self.head.predict(self._phi(X))

    def predict_proba(self, X):
        return self.head.predict_proba(self._phi(X))

    @property
    def classes_(self):
        return self.head.classes_


def _select_kernel(task, make_map, grid, X, y, seed, metric) -> Selected:
    """v6 selection for a random-feature map with a bandwidth (RFF, Nystrom).

    For each bandwidth, one map fit on the inner fit split and the whole penalty path on its features (ridge: one
    eigendecomposition; logistic: one fit per C, ties broken by validation log-loss); the winning (gamma, penalty)
    is refit, map and head, on the whole training split. The same models as the v5 route, organised so that a
    bandwidth costs one map rather than one per penalty.
    """
    t0 = time.perf_counter()
    clf = task == "classification"
    fit_idx, val_idx = inner_split(y, task, seed)
    gammas = list(dict.fromkeys(g for g, _ in grid))
    pens = list(dict.fromkeys(c for _, c in grid))
    best, best_ll = (-np.inf, grid[0]), np.inf
    path = []  # lbfgs fits on the validation path (convergence audit)
    for g in gammas:
        fmap = make_map(g, X[fit_idx])
        Pf, Pv = fmap.transform(X[fit_idx]).astype(np.float32), fmap.transform(X[val_idx]).astype(np.float32)
        if clf:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = None
                for c in pens:  # converged fits, each started from the previous penalty's solution
                    m = warm_from(linear_head(task, "l2", c, seed, wide=True), m).fit(Pf, y[fit_idx])
                    path.append(iters_of(m))
                    s = primary_score(task, y[val_idx], m, Pv, metric)
                    ll = _val_log_loss(m, Pv, y[val_idx])
                    if s > best[0] + 1e-12 or (abs(s - best[0]) <= 1e-12 and ll < best_ll):
                        best, best_ll = (s, (g, c)), ll
        else:
            F = np.vstack([Pf, Pv])
            yy = np.concatenate([y[fit_idx], y[val_idx]])
            scores = ridge_val_scores(F, yy, np.arange(len(Pf)), np.arange(len(Pf), len(F)), pens)
            for c, s in zip(pens, scores):
                if s > best[0]:
                    best = (s, (g, c))
        del Pf, Pv
    g, c = best[1]
    fmap = make_map(g, X)
    P = fmap.transform(X).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        head = linear_head(task, "l2", c, seed, wide=True).fit(P, y) if clf else fit_ridge(P, y, c)
    record_path(head, path)
    return Selected(_MapModel(fmap, head), (g, c), float(best[0]), time.perf_counter() - t0, len(grid) + 1)


def _bw_info(sel, grid) -> dict:
    """Where the selected bandwidth sits in its grid (for the edge-hit audit)."""
    gs = sorted({g for g, _ in grid})
    return {"gamma_index": gs.index(sel.param[0]), "n_gammas": len(gs)}


def _scale_info(f) -> dict:
    """The per-block divisors of a triangle code (its maximum activation on the first 5,000 training rows)."""
    sc = [m[-1] for e in f.encoders_ for m in getattr(e, "models", getattr(e, "centres", []))]
    return {"block_scales": [float(x) for x in sc]} if sc else {}


def _rescale(Ftr, groups, how):
    """Per-column multipliers replacing the per-block max scaling: 'std' (unit column s.d.) or 'fro' (unit mean
    squared row norm per block), both computed on the training split."""
    import scipy.sparse as sp

    n, p = Ftr.shape
    s1, s2 = np.zeros(p), np.zeros(p)
    for a in range(0, n, 8192):  # column sums in float64, a chunk of rows at a time (no dense copy of the code)
        B = Ftr[a:a + 8192]
        B = (B.toarray() if sp.issparse(B) else np.asarray(B)).astype(np.float64)
        s1 += B.sum(axis=0)
        s2 += (B * B).sum(axis=0)
    s = np.ones(p)
    if how == "std":
        sd = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0.0))
        s = np.where(sd > 1e-12, 1.0 / np.maximum(sd, 1e-12), 1.0)
    else:
        for g in groups:
            ms = float(s2[g["start"]:g["stop"]].sum() / n)  # mean squared row norm of the block
            s[g["start"]:g["stop"]] = 1.0 / np.sqrt(ms) if ms > 0 else 1.0
    return s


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


class _ChunkedPredict:
    """Predict a fitted in-context model (TabPFN, TabICL) on test rows a chunk at a time.

    In both models a test row attends to the training rows only, never to other test rows, so chunking changes the
    memory needed, not the predictions (on breast_cancer and diabetes, chunks of 16 rows reproduce the whole-set
    predictions exactly for TabICL and to 2e-7 relative for TabPFN). A 20k-row test set at once exhausts the 8 GB
    Metal pool of a 16 GB Mac.
    """

    def __init__(self, model, rows: int = 2048):
        self.model, self.rows = model, rows
        self._last = None  # (X, probabilities): the metrics ask for labels, then probabilities, of the same rows

    @property
    def classes_(self):
        return self.model.classes_

    def _map(self, f, X):
        return np.concatenate([f(X[a:a + self.rows]) for a in range(0, len(X), self.rows)])

    def predict(self, X):
        # a classifier's label is its most probable class (as in TabPFN's and TabICL's own predict), so the
        # probabilities are computed once, not once for labels and again for probabilities
        if hasattr(self.model, "predict_proba"):
            return np.asarray(self.classes_)[self.predict_proba(X).argmax(1)]
        return self._map(self.model.predict, X)

    def predict_proba(self, X):
        if self._last is None or self._last[0] is not X:
            P = self._map(self.model.predict_proba, X)
            P.setflags(write=False)  # shared between predict and the metrics: nobody may edit it in place
            self._last = (X, P)
        return self._last[1]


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


def _key(X) -> tuple:
    """A cheap identity for a row subset (the fit split, the validation split, the full training split)."""
    X = np.asarray(X)
    return X.shape, X[:3].tobytes(), X[-3:].tobytes()


def _evict(memo, gamma, rows=None):
    """Drop maps and transformed rows of other bandwidths, and all transformed rows when the model is fit on a new
    row set (the refit). The grid is bandwidth-major, so memory stays at about one map and the fit, validation (or
    full, test) feature matrices of one bandwidth."""
    if rows is not None and memo.get("_rows") != rows:
        memo["_rows"] = rows
        for k in [k for k in memo if k[0] == "phi"]:
            del memo[k]
    for k in [k for k in memo if k[0] in ("phi", "map") and k[1] != gamma]:
        del memo[k]


class _NystromModel:
    """Nystroem (RBF, uniformly sampled landmarks) + linear head as one estimator.

    ``memo`` (shared across one grid search) reuses the map and the transformed rows for each (gamma, row set), so a
    penalty path costs one map per bandwidth; the fitted model is the same as without it.
    """

    def __init__(self, task, gamma, c, D, seed, memo=None):
        self.task, self.gamma, self.c, self.D, self.seed = task, gamma, c, D, seed
        self.memo = {} if memo is None else memo

    def _phi(self, X):
        k = ("phi", self.gamma, id(self.map), _key(X))
        if k not in self.memo:
            _evict(self.memo, self.gamma)
            self.memo[k] = self.map.transform(X).astype(np.float32)
        return self.memo[k]

    def fit(self, X, y):
        from sklearn.kernel_approximation import Nystroem

        _evict(self.memo, self.gamma, _key(X))
        k = ("map", self.gamma, _key(X))
        if k not in self.memo:
            self.memo[k] = Nystroem(kernel="rbf", gamma=self.gamma, n_components=min(self.D, len(X)),
                                    random_state=self.seed).fit(X)
        self.map = self.memo[k]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.head = linear_head(self.task, "l2", self.c, self.seed).fit(self._phi(X), y)
        return self

    def predict(self, X):
        return self.head.predict(self._phi(X))

    def predict_proba(self, X):
        return self.head.predict_proba(self._phi(X))

    @property
    def classes_(self):
        return self.head.classes_


class _RFFModel:
    """RBFSampler + linear head as one estimator (features memoised per gamma)."""

    def __init__(self, task, gamma, c, D, seed, memo):
        self.task, self.gamma, self.c, self.D, self.seed, self.memo = task, gamma, c, D, seed, memo

    def _phi(self, X):
        k = ("phi", self.gamma, _key(X))
        if k not in self.memo:
            _evict(self.memo, self.gamma)
            self.memo[k] = self.rbf.transform(X).astype(np.float32)
        return self.memo[k]

    def fit(self, X, y):
        # RBFSampler's random directions depend only on (gamma, seed, d), so the memo can key on gamma and rows
        _evict(self.memo, self.gamma, _key(X))
        self.rbf = RBFSampler(gamma=self.gamma, n_components=self.D, random_state=self.seed).fit(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.head = linear_head(self.task, "l2", self.c, self.seed).fit(self._phi(X), y)
        return self

    def predict(self, X):
        return self.head.predict(self._phi(X))

    def predict_proba(self, X):
        return self.head.predict_proba(self._phi(X))
