"""Helpers shared by the analysis experiments."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..heads import default_grid, linear_head, select_and_fit
from ..metrics import full_metrics


def select_columns(F: sp.csr_matrix, groups: list[dict], keep) -> sp.csr_matrix:
    cols = np.concatenate([np.arange(g["start"], g["stop"]) for g in groups if keep(g)] or [np.array([], int)])
    return F[:, cols]


def fit_eval_l2(Ftr, ytr, Fte, split, seed, penalty="l2", class_weight=None, wide=False):
    """Select C / alpha on the inner validation split, refit, score once on the test split.

    ``val_score`` is the winner's inner-validation score: comparing it across feature sets is a
    test-clean way to choose between them. ``wide`` uses the v6 protocol of :mod:`cbc.heads` (nine-value path,
    dense fits where cheap, ties broken by validation log-loss); ``grid_edge`` records whether the chosen
    penalty sits at an end of its path.
    """
    from ..heads import edge_of, select_ridge_path, solver_info

    task = split.task
    grid = default_grid(task, penalty, wide)
    if wide and task == "regression" and penalty == "l2":  # exact path in float64 from one eigendecomposition
        sel = select_ridge_path(Ftr, ytr, grid, seed)
    else:
        sel = select_and_fit(lambda p: linear_head(task, penalty, p, seed, class_weight=class_weight, wide=wide),
                             grid, Ftr, ytr, task, seed, metric=split.metric, densify=wide, tiebreak=wide)
    m = full_metrics(task, split.y_test, sel.model, Fte, split.y_std, split.metric)
    return {**m, "param": sel.param, "val_score": sel.val_score, "head_seconds": sel.fit_seconds,
            "n_features": int(Ftr.shape[1]), "grid_edge": edge_of(sel.param, grid), "grid": "wide" if wide else "narrow",
            **solver_info(sel.model)}


MAX_TRAIN = 20_000  # training rows used by the v5 analyses (stratified subsample on larger sets), as in soft_random


def cap_split(split, seed, max_train=MAX_TRAIN):
    """The same split with at most ``max_train`` training rows (stratified for classification); test untouched."""
    from .. import data
    from ..methods import _cap

    if len(split.y_train) <= max_train:
        return split
    idx = _cap(split.y_train, max_train, seed, split.task == "classification")
    return data.Split(**{**split.__dict__, "X_train": split.X_train[idx], "y_train": split.y_train[idx]})


def slim(row: dict) -> dict:
    """Drop the bulky per-block fields that run_method attaches (they are not used by these analyses)."""
    return {k: v for k, v in row.items() if k not in ("attribution", "family_seconds")}
