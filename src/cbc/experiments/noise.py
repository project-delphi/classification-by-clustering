"""E16 (v5) - useless features: how much does each method lose when uninformative columns are added?

Clusterings weigh every input equally. If many inputs carry no signal, distances, and so cells and triangle codes,
are dominated by noise, and nothing downstream can undo that: the read-out only sees the code. Supervised
learners that pick their own inputs (boosting) or weigh them (a linear model) should suffer much less.

For each dataset we append ``ratio * d`` columns of independent standard-normal noise (the real inputs are
standardised, so the noise has the same scale), to the training and the test rows alike, and rerun the same
methods with the shared protocol. ``ratio`` 0 is the clean data; 1 doubles the width; 4 makes four in five inputs
useless. The extended bank adds per-feature bins and k-means on random feature triples, which see raw inputs one
or three at a time: a test of whether random-subspace clustering resists noise columns.
"""

from __future__ import annotations

import numpy as np

from .. import data
from ..methods import FeatureCache, run_method
from .common import cap_split, fit_eval_l2, slim

RATIOS = [0, 1, 4]
METHODS = ["linear_l2", "scf_l2", "scf_ext_l2", "rsc_l2", "hgb", "knn"]


def tasks(cfg):
    c = cfg["noise"]
    return [{"dataset": d, "seed": s, "ratio": r} for d in c["datasets"] for s in c["seeds"]
            for r in c.get("ratios", RATIOS)]


def add_noise(split, ratio, seed):
    """Append ratio * d standard-normal columns to the training and test inputs (seeded by task)."""
    q = int(ratio * split.X_train.shape[1])
    if q == 0:
        return split
    rng = np.random.default_rng([seed, 1601, q])
    Ntr = rng.standard_normal((len(split.X_train), q)).astype(split.X_train.dtype)
    Nte = rng.standard_normal((len(split.X_test), q)).astype(split.X_test.dtype)
    return data.Split(**{**split.__dict__, "X_train": np.hstack([split.X_train, Ntr]),
                         "X_test": np.hstack([split.X_test, Nte])})


def run(task, cfg):
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    seed, ratio = task["seed"], task["ratio"]
    clean = cap_split(data.split_dataset(ds, seed), seed)
    split = add_noise(clean, ratio, seed)
    cache = FeatureCache(pca_dim=cfg.get("pca_dim", 64))
    rows = []
    for m in cfg["noise"].get("methods", METHODS):
        if m == "scf_ext_l2":
            _, Ftr, Fte, _, _ = cache.scf(split, seed, bank="extended")
            r = fit_eval_l2(Ftr, split.y_train, Fte, split, seed)
        else:
            r = slim(run_method(m, split, seed, cache))
        rows.append({**r, "method": m})
    d = clean.X_train.shape[1]
    for r in rows:
        r.update(dataset=ds.name, task=ds.task, seed=seed, ratio=ratio, d=d, n_noise=split.X_train.shape[1] - d,
                 n_train=len(split.y_train))
    return rows
