"""Helpers shared by the analysis experiments."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..heads import default_grid, linear_head, select_and_fit
from ..metrics import full_metrics


def select_columns(F: sp.csr_matrix, groups: list[dict], keep) -> sp.csr_matrix:
    cols = np.concatenate([np.arange(g["start"], g["stop"]) for g in groups if keep(g)] or [np.array([], int)])
    return F[:, cols]


def fit_eval_l2(Ftr, ytr, Fte, split, seed, penalty="l2"):
    task = split.task
    sel = select_and_fit(lambda p: linear_head(task, penalty, p, seed), default_grid(task, penalty),
                         Ftr, ytr, task, seed, metric=split.metric)
    m = full_metrics(task, split.y_test, sel.model, Fte, split.y_std, split.metric)
    return {**m, "param": sel.param, "head_seconds": sel.fit_seconds, "n_features": int(Ftr.shape[1])}
