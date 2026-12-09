"""Helpers shared by the analysis experiments."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..heads import default_grid, linear_head, select_and_fit
from ..metrics import full_metrics


def select_columns(F: sp.csr_matrix, groups: list[dict], keep) -> sp.csr_matrix:
    cols = np.concatenate([np.arange(g["start"], g["stop"]) for g in groups if keep(g)] or [np.array([], int)])
    return F[:, cols]


def fit_eval_l2(Ftr, ytr, Fte, split, seed, penalty="l2", class_weight=None):
    """Select C / alpha on the inner validation split, refit, score once on the test split.

    ``val_score`` is the winner's inner-validation score: comparing it across feature sets is a
    test-clean way to choose between them.
    """
    task = split.task
    sel = select_and_fit(lambda p: linear_head(task, penalty, p, seed, class_weight=class_weight),
                         default_grid(task, penalty), Ftr, ytr, task, seed, metric=split.metric)
    m = full_metrics(task, split.y_test, sel.model, Fte, split.y_std, split.metric)
    return {**m, "param": sel.param, "val_score": sel.val_score, "head_seconds": sel.fit_seconds,
            "n_features": int(Ftr.shape[1])}
