"""E18 (v6, post hoc) - the triangle code's threshold: mean distance (the RTC code) or median distance?

The triangle code of a point x around centres c_1..c_k is max(0, t(x) - |x - c_j|), where the threshold t(x) is the
point's mean distance to the k centres (Coates et al., 2011). With random centres a few far-away ones pull that mean
up, so more centres switch on; the median is not moved by them and switches on exactly half the centres for every
point. Both arms use the same random centres, drawn exactly as in E14 (``soft_activation``: the same training
subsample and the same 4 draws at each k in 8, 32, 128, 512), so the "mean" arm repeats E14's "triangle" arm and the
comparison is paired. Both are read out by the same L2 model under the shared selection protocol.

Added after the confirmatory results were seen, so it is exploratory: it runs on the eight exploration sets and does
not enter the planned comparisons of ``reviews/analysis_plan.md``.
"""

from __future__ import annotations

import numpy as np

from .. import data
from ..encoders import triangle
from ..stack import ClusterStackFeaturizer, cap_bank
from .common import fit_eval_l2
from .soft_activation import N_DRAWS
from .soft_random import KS, MAX_TRAIN, _dist

THRESHOLDS = ["mean", "median"]


def tasks(cfg):
    c = cfg.get("tri_threshold", {})
    return [{"dataset": d, "seed": s} for d in c.get("datasets", []) for s in c.get("seeds", [0])]


def _code(threshold, C, Ztr, Zte):
    """Triangle code around centres C with the given threshold, scaled by its training maximum."""
    a, b = triangle(_dist(Ztr, C), threshold), triangle(_dist(Zte, C), threshold)
    s = float(a.max()) or 1.0
    return a / s, b / s


def run(task, cfg):
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    split = data.split_dataset(ds, task["seed"])
    seed = task["seed"]
    rng = np.random.default_rng(seed + 303)  # E14's centre stream, so the mean arm repeats its triangle arm
    clf = split.task == "classification"
    if len(split.y_train) > MAX_TRAIN:
        from ..methods import _cap

        idx = _cap(split.y_train, MAX_TRAIN, seed, clf)
        split = data.Split(**{**split.__dict__, "X_train": split.X_train[idx], "y_train": split.y_train[idx]})
    f = ClusterStackFeaturizer({}, pca_dim=cfg.get("pca_dim", 64), random_state=seed).fit(split.X_train)
    Ztr, Zte = f._space(split.X_train), f._space(split.X_test)
    n = len(Ztr)
    ks = cap_bank({"kmeans": {"ks": KS}}, n)["kmeans"]["ks"]
    sets = [[Ztr[rng.choice(n, min(k, n), replace=False)] for k in ks] for _ in range(N_DRAWS)]
    wide = bool(cfg.get("tri_threshold", {}).get("wide", False))
    rows = []
    for thr in THRESHOLDS:
        parts = [_code(thr, C, Ztr, Zte) for cs in sets for C in cs]
        A, B = np.hstack([p[0] for p in parts]), np.hstack([p[1] for p in parts])
        r = fit_eval_l2(A, split.y_train, B, split, seed, wide=wide)
        rows.append({**r, "variant": thr, "active_share": float((A > 0).mean())})  # share of centres switched on
    for r in rows:
        r.update(dataset=ds.name, task=ds.task, seed=seed, n_train=n, n_cols=int(sum(len(c) for cs in sets for c in cs)))
    return rows
