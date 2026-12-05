"""E1 - main benchmark: every method on every dataset, repeated splits."""

from __future__ import annotations

import time

from .. import data
from ..methods import ALL_METHODS, FeatureCache, run_method


def tasks(cfg):
    c = cfg["benchmark"]
    out = []
    for name in c["datasets"]:
        ds = data.REGISTRY[name]
        seeds = c["seeds_small"] if ds.difficulty == "easy" or name in c.get("small", []) else c["seeds"]
        for s in seeds:
            out.append({"dataset": name, "seed": s})
    return out


def run(task, cfg):
    c = cfg["benchmark"]
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    sp = data.split_dataset(ds, task["seed"])
    cache = FeatureCache(pca_dim=cfg.get("pca_dim", 64))
    rows = []
    for m in c.get("methods", ALL_METHODS):
        t = time.perf_counter()
        r = run_method(m, sp, task["seed"], cache, rf_jobs=cfg.get("threads_per_worker", 2))
        r.update(method=m, dataset=ds.name, task=ds.task, difficulty=ds.difficulty, seed=task["seed"],
                 n_train=len(sp.y_train), n_test=len(sp.y_test), d=ds.X.shape[1],
                 n_classes=ds.n_classes, wall_seconds=time.perf_counter() - t, fingerprint=ds.fingerprint())
        rows.append(r)
    return rows
