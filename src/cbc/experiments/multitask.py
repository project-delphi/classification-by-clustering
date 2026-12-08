"""E13 (v4) - where a fixed code wins: many prediction tasks on one input table.

A label-free representation is fit once; every new target then costs one linear fit. With a ridge read-out the
saving is larger still: one eigendecomposition of the code's Gram matrix serves *every* target and *every*
regularisation strength. We test this on the one-vs-rest tasks of multi-class datasets (one binary detector
per class, scored by AUC), comparing total wall time and mean AUC.

  rsc_shared     random triangle code + ridge, all tasks and all alphas from one eigendecomposition
  scf_shared     default stacked code + ridge, shared the same way
  linear_shared  ridge on the raw inputs, shared (the floor)
  rsc_logistic   random triangle code + L2 logistic regression, one model per task (no sharing)
  hgb            gradient boosting, one model per task with its benchmark grid
  catboost       pre-tuned CatBoost, one model per task (if the "modern" group is installed)

A second part ("kernels") adds the same shared ridge on two classical random-feature maps of the same width as
RTC, so the saving can be credited to the shared fit rather than to clustering:
  rff_shared      random Fourier features of the standardised inputs, bandwidth chosen per task
  nystrom_shared  Nystrom (Gaussian kernel, uniform landmarks) in the 64-d PCA space, bandwidth chosen per task

Every method uses the benchmark's inner 80/20 split of the training data for selection.
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .. import data
from ..heads import RIDGE_GRID, default_grid, linear_head, select_and_fit
from ..stack import RANDOM_TRIANGLE_BANK, ClusterStackFeaturizer, resolve_bank


def tasks(cfg):
    c = cfg["multitask"]
    parts = c.get("parts", ["main"])
    return [({"dataset": d, "seed": s} if p == "main" else {"dataset": d, "seed": s, "part": p})
            for d in c["datasets"] for s in c["seeds"] for p in parts]


class SharedRidge:
    """Ridge for many targets and many alphas from one eigendecomposition of the centred Gram matrix."""

    def fit(self, F, Y):
        self.mu, self.ym = F.mean(0), Y.mean(0)
        Fc = F - self.mu
        s, V = np.linalg.eigh(Fc.T @ Fc)
        self.s, self.V = np.clip(s, 0, None), V
        self.B = V.T @ (Fc.T @ (Y - self.ym))
        return self

    def coef(self, alpha):
        return self.V @ (self.B / (self.s + alpha)[:, None])

    def decision(self, F, alpha):
        return (F - self.mu) @ self.coef(alpha) + self.ym


def _dense(F):
    return np.asarray(F.todense(), dtype=np.float64) if hasattr(F, "todense") else np.asarray(F, dtype=np.float64)


def _shared(Ftr, Fte, Y, Yte, seed, return_val=False):
    """Select alpha per task on the inner split, refit on all training rows, AUC per task on the test split."""
    idx = np.arange(len(Y))
    fit_i, val_i = train_test_split(idx, test_size=0.2, random_state=seed + 991, stratify=Y.argmax(1))
    m = SharedRidge().fit(Ftr[fit_i], Y[fit_i])
    val = np.stack([[roc_auc_score(Y[val_i, t], m.decision(Ftr[val_i], a)[:, t]) for t in range(Y.shape[1])]
                    for a in RIDGE_GRID])  # (alphas, tasks)
    best = np.asarray(RIDGE_GRID)[val.argmax(0)]
    full = SharedRidge().fit(Ftr, Y)
    test = [float(roc_auc_score(Yte[:, t], full.decision(Fte, best[t])[:, t])) for t in range(Y.shape[1])]
    return (test, val.max(0).tolist()) if return_val else test


def _shared_bandwidths(feats, gammas, Y, Yte, seed):
    """Shared ridge for each bandwidth; per task, keep the bandwidth with the best inner-validation AUC."""
    runs = [_shared(*feats(g), Y, Yte, seed, return_val=True) for g in gammas]
    best = np.argmax(np.array([r[1] for r in runs]), axis=0)
    return [runs[b][0][t] for t, b in enumerate(best)]


def _kernels(split, Y, Yte, seed, cfg, record):
    from sklearn.kernel_approximation import Nystroem, RBFSampler

    D = sum(RANDOM_TRIANGLE_BANK["random-voronoi"]["ks"]) * RANDOM_TRIANGLE_BANK["random-voronoi"]["n_draws"]
    Xtr, Xte = split.X_train.astype(np.float64), split.X_test.astype(np.float64)
    t0 = time.perf_counter()
    d = Xtr.shape[1]

    def rff(g):
        m = RBFSampler(gamma=g, n_components=D, random_state=seed).fit(Xtr)
        return m.transform(Xtr), m.transform(Xte)

    record("rff_shared", t0, _shared_bandwidths(rff, [0.25 / d, 1.0 / d, 4.0 / d], Y, Yte, seed), n_features=D)
    t0 = time.perf_counter()
    f = ClusterStackFeaturizer({}, pca_dim=cfg.get("pca_dim", 64), random_state=seed).fit(split.X_train)
    Ztr, Zte = f._space(split.X_train).astype(np.float64), f._space(split.X_test).astype(np.float64)
    dz = Ztr.shape[1]

    def nys(g):
        m = Nystroem(kernel="rbf", gamma=g, n_components=min(D, len(Ztr)), random_state=seed).fit(Ztr)
        return m.transform(Ztr), m.transform(Zte)

    record("nystrom_shared", t0, _shared_bandwidths(nys, [0.25 / dz, 1.0 / dz, 4.0 / dz], Y, Yte, seed), n_features=D)


def _per_task(make, grid, X, Xte, Y, Yte, seed):
    out = []
    for t in range(Y.shape[1]):
        sel = select_and_fit(make, grid, X, Y[:, t], "classification", seed, metric="auc")
        p = sel.model.predict_proba(Xte)[:, 1]
        out.append(float(roc_auc_score(Yte[:, t], p)))
    return out


def run(task, cfg):
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    split = data.split_dataset(ds, task["seed"])
    seed = task["seed"]
    threads = cfg.get("threads_per_worker", 2)
    classes = np.unique(split.y_train)
    Y = (split.y_train[:, None] == classes[None, :]).astype(np.float64)
    Yte = (split.y_test[:, None] == classes[None, :]).astype(np.float64)
    T = len(classes)
    rows = []

    def record(method, t0, aucs, feat_s=0.0, **extra):
        rows.append({"method": method, "seconds": time.perf_counter() - t0, "feat_seconds": feat_s,
                     "mean_auc": float(np.mean(aucs)), "aucs": aucs, "n_tasks": T, **extra})

    if task.get("part") == "kernels":
        _kernels(split, Y, Yte, seed, cfg, record)
        for r in rows:
            r.update(dataset=ds.name, seed=seed, n_train=len(split.y_train), threads=cfg.get("threads_per_worker", 2))
        return rows

    for name, bank in (("rsc_shared", "random-triangle"), ("scf_shared", None)):
        t0 = time.perf_counter()
        f = ClusterStackFeaturizer(resolve_bank(bank), pca_dim=cfg.get("pca_dim", 64), random_state=seed)
        Ftr = _dense(f.fit_transform(split.X_train))
        Fte = _dense(f.transform(split.X_test))
        feat_s = time.perf_counter() - t0
        record(name, t0, _shared(Ftr, Fte, Y, Yte, seed), feat_s, n_features=Ftr.shape[1])
        if name == "rsc_shared":
            t1 = time.perf_counter()
            aucs = _per_task(lambda c: linear_head("classification", "l2", c, seed), default_grid("classification", "l2"),
                             Ftr.astype(np.float32), Fte.astype(np.float32), Y, Yte, seed)
            rows.append({"method": "rsc_logistic", "seconds": time.perf_counter() - t1 + feat_s, "feat_seconds": feat_s,
                         "mean_auc": float(np.mean(aucs)), "aucs": aucs, "n_tasks": T})
    t0 = time.perf_counter()
    record("linear_shared", t0, _shared(split.X_train.astype(np.float64), split.X_test.astype(np.float64), Y, Yte, seed))

    from sklearn.ensemble import HistGradientBoostingClassifier

    t0 = time.perf_counter()
    aucs = _per_task(lambda p: HistGradientBoostingClassifier(learning_rate=p, max_iter=500, early_stopping=True,
                                                              validation_fraction=0.1, random_state=seed),
                     [0.05, 0.2], split.X_train, split.X_test, Y, Yte, seed)
    record("hgb", t0, aucs)
    try:
        import pytabkit

        t0 = time.perf_counter()
        aucs = []
        for t in range(T):
            m = pytabkit.CatBoost_TD_Classifier(random_state=seed, n_threads=threads, verbosity=0)
            m.fit(split.X_train, Y[:, t].astype(int))
            aucs.append(float(roc_auc_score(Yte[:, t], m.predict_proba(split.X_test)[:, 1])))
        record("catboost", t0, aucs)
    except ImportError:
        pass
    for r in rows:
        r.update(dataset=ds.name, seed=seed, n_train=len(split.y_train), threads=threads)
    return rows
