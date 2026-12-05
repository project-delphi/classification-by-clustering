"""E5 - the L1 regularisation path over the stacked bank.

Which clustering families and granularities does a sparse read-out keep as
the penalty is relaxed? Records test score, number of active cluster cells and
per-family coefficient mass at every point of the path.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from .. import data
from ..heads import linear_head
from ..methods import coef_attribution
from ..metrics import full_metrics
from ..stack import ClusterStackFeaturizer


def tasks(cfg):
    c = cfg["sparsity"]
    return [{"dataset": d, "seed": s} for d in c["datasets"] for s in c["seeds"]]


def run(task, cfg):
    c = cfg["sparsity"]
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    split = data.split_dataset(ds, task["seed"])
    seed = task["seed"]
    f = ClusterStackFeaturizer(pca_dim=cfg.get("pca_dim", 64), random_state=seed).fit(split.X_train)
    Ftr, Fte = f.transform(split.X_train), f.transform(split.X_test)
    if ds.task == "classification":
        grid = np.logspace(-3, 1.5, c.get("n_points", 12))
    else:
        grid = np.logspace(-0.5, -4, c.get("n_points", 12))
    rows = []
    for p in grid:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m = linear_head(ds.task, "l1", float(p), seed).fit(Ftr, split.y_train)
        met = full_metrics(ds.task, split.y_test, m, Fte, split.y_std)
        att = coef_attribution(m, f.groups_)
        rows.append({**met, "strength": float(p), "nnz": int(sum(a["nnz"] for a in att)),
                     "n_features": int(Ftr.shape[1]), "attribution": att,
                     "dataset": ds.name, "task": ds.task, "seed": seed})
    return rows
