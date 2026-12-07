"""E12 - class imbalance: does re-weighting the classes help?

On the binary sets where the rarer class is under ~30% of rows, each method is fit twice, once as in
the benchmark and once with ``class_weight="balanced"`` (every class carries the same total weight in
the loss). Hyper-parameters are selected on the primary metric as everywhere else. We report the
primary metric (ROC-AUC or accuracy) and the threshold-dependent scores imbalance is usually about:
balanced accuracy and the minority class's recall and F1. Re-weighting shifts the decision threshold
and the predicted probabilities (log-loss), while a ranking score such as AUC can only move through
the regularised fit.
"""

from __future__ import annotations

import time

from sklearn.ensemble import HistGradientBoostingClassifier

from .. import data
from ..heads import default_grid, linear_head, select_and_fit
from ..methods import FeatureCache
from ..metrics import full_metrics

WEIGHTS = {"none": None, "balanced": "balanced"}


def tasks(cfg):
    c = cfg["balance"]
    return [{"dataset": d, "seed": s} for d in c["datasets"] for s in c["seeds"]]


def _eval(make, grid, Xtr, Xte, split, seed):
    sel = select_and_fit(make, grid, Xtr, split.y_train, split.task, seed, metric=split.metric)
    return {**full_metrics(split.task, split.y_test, sel.model, Xte, 1.0, split.metric), "param": sel.param,
            "val_score": sel.val_score}


def run(task, cfg):
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    split = data.split_dataset(ds, task["seed"])
    seed = task["seed"]
    cache = FeatureCache(pca_dim=cfg.get("pca_dim", 64))
    _, Ftr, Fte, _, _ = cache.scf(split, seed)
    grid = default_grid("classification", "l2")
    rows = []
    for wname, cw in WEIGHTS.items():
        t = time.perf_counter()
        rows.append({**_eval(lambda p, cw=cw: linear_head("classification", "l2", p, seed, class_weight=cw), grid,
                             Ftr, Fte, split, seed), "method": "scf_l2", "weight": wname})
        rows.append({**_eval(lambda p, cw=cw: linear_head("classification", "l2", p, seed, class_weight=cw), grid,
                             split.X_train, split.X_test, split, seed), "method": "linear_l2", "weight": wname})
        rows.append({**_eval(lambda p, cw=cw: HistGradientBoostingClassifier(
            learning_rate=p, max_iter=500, early_stopping=len(split.y_train) >= 3000, validation_fraction=0.1,
            class_weight=cw, random_state=seed), [0.05, 0.2], split.X_train, split.X_test, split, seed),
            "method": "hgb", "weight": wname})
        for r in rows[-3:]:
            r["seconds"] = time.perf_counter() - t
    pos = float(min(split.y_train.mean(), 1 - split.y_train.mean()))
    for r in rows:
        r.update(dataset=ds.name, task=ds.task, seed=seed, domain=ds.domain, minority_share=pos,
                 n_train=len(split.y_train))
    return rows
