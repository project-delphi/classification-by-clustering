"""E17 (v5) - codes for other learners: does appending cluster codes to the raw inputs help a learner that is
not linear?

A linear model gains from cluster codes because it cannot bend on its own. Boosted trees already cut the input
space into cells, and kNN already predicts from a point's neighbourhood, so the same codes may add little, or,
for kNN, dilute the distances with thousands of columns. Each learner is fit on

    raw        the standardised inputs alone
    raw+tri    the inputs plus the triangle codes of the bank's two coarse k-means (k = 8, 32): 40 graded columns,
               the "distance to centroid" features often appended for trees
    raw+code   the inputs plus the whole stacked code (linear and kNN only: boosting on thousands of columns
               is too slow to run at this scale, and the histogram trees do not take sparse input)

with the learner's usual grid and the shared selection protocol. The codes are fit on the training inputs only.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from .. import data
from ..heads import default_grid, linear_head, select_and_fit
from ..methods import FeatureCache
from ..metrics import full_metrics
from .common import cap_split, select_columns

LEARNERS = ["linear_l2", "knn", "hgb"]
TRI_KS = (8, 32)


def tasks(cfg):
    c = cfg["append"]
    return [{"dataset": d, "seed": s} for d in c["datasets"] for s in c["seeds"]]


def _learner(name, split, seed, n):
    task, clf = split.task, split.task == "classification"
    if name == "linear_l2":
        return (lambda p: linear_head(task, "l2", p, seed)), default_grid(task, "l2")
    if name == "knn":
        K = KNeighborsClassifier if clf else KNeighborsRegressor
        return (lambda k: K(n_neighbors=min(k, n // 2), weights="distance")), [1, 5, 15, 45]
    H = HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor
    return (lambda p: H(learning_rate=p, max_iter=500, early_stopping=n >= 3000, validation_fraction=0.1,
                        random_state=seed)), [0.05, 0.2]


def run(task, cfg):
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    seed = task["seed"]
    split = cap_split(data.split_dataset(ds, seed), seed)
    _, Ftr, Fte, _, groups = FeatureCache(pca_dim=cfg.get("pca_dim", 64)).scf(split, seed)
    keep = lambda g: g["family"] == "kmeans-tri" and g["k"] in TRI_KS  # noqa: E731
    Ttr, Tte = (select_columns(F, groups, keep).toarray() for F in (Ftr, Fte))
    Xtr, Xte = split.X_train, split.X_test
    inputs = {"raw": (Xtr, Xte), "raw+tri": (np.hstack([Xtr, Ttr]), np.hstack([Xte, Tte])),
              "raw+code": (sp.hstack([sp.csr_matrix(Xtr), Ftr], format="csr"),
                           sp.hstack([sp.csr_matrix(Xte), Fte], format="csr"))}
    rows = []
    for lname in cfg["append"].get("learners", LEARNERS):
        make, grid = _learner(lname, split, seed, len(split.y_train))
        for iname, (A, B) in inputs.items():
            if lname == "hgb" and iname == "raw+code":
                continue
            sel = select_and_fit(make, grid, A, split.y_train, split.task, seed, metric=split.metric)
            m = full_metrics(split.task, split.y_test, sel.model, B, split.y_std, split.metric)
            rows.append({**m, "learner": lname, "inputs": iname, "param": sel.param, "val_score": sel.val_score,
                         "head_seconds": sel.fit_seconds, "n_features": int(A.shape[1])})
    for r in rows:
        r.update(dataset=ds.name, task=ds.task, seed=seed, n_train=len(split.y_train))
    return rows
