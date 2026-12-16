"""E4 - label efficiency.

Clusterings are unsupervised, so SCF can be fit on *all* training inputs while
the linear read-out sees only a labelled fraction. Baselines see only the
labelled fraction. The test split is never used for any fitting.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from .. import data
from ..data import Split
from ..methods import FeatureCache, run_method


def tasks(cfg):
    c = cfg["label_efficiency"]
    return [{"dataset": d, "seed": s, "fraction": f}
            for d in c["datasets"] for s in c["seeds"] for f in c["fractions"]]


def _labelled_subset(split: Split, fraction: float, seed: int) -> np.ndarray:
    n = len(split.y_train)
    if fraction >= 1.0:
        return np.arange(n)
    n_lab = max(int(round(fraction * n)), 20)
    strat = split.y_train if split.task == "classification" else None
    try:
        idx, _ = train_test_split(np.arange(n), train_size=n_lab, random_state=seed + 7, stratify=strat)
    except ValueError:
        idx, _ = train_test_split(np.arange(n), train_size=n_lab, random_state=seed + 7)
    return np.sort(idx)


def run(task, cfg):
    c = cfg["label_efficiency"]
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    full = data.split_dataset(ds, task["seed"])
    idx = _labelled_subset(full, task["fraction"], task["seed"])
    lab = Split(full.X_train[idx], full.X_test, full.y_train[idx], full.y_test, full.task, full.y_mean, full.y_std, full.metric)
    cache = FeatureCache(pca_dim=cfg.get("pca_dim", 64))
    # SCF: clusterings see every training input (labels hidden), head sees `idx` only
    f, Ftr, Fte, fit_s, groups = cache.scf(full, task["seed"])
    cache.store[("scf", None, False)] = (f, Ftr[idx], Fte, fit_s, groups)
    rows = []
    for m in c["methods"]:
        split = lab
        r = run_method(m, split, task["seed"], cache, rf_jobs=cfg.get("threads_per_worker", 2))
        r.pop("attribution", None)
        rows.append({**r, "method": m})
    for r in rows:
        r.update(dataset=ds.name, task=ds.task, seed=task["seed"], fraction=task["fraction"], n_labelled=len(idx))
    return rows
