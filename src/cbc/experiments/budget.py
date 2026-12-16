"""E21 (post hoc) - do fitted centres pay when there are only a few of them?

RTC and LTC spend 2,720 columns, so the main comparison says nothing about small codes, which is where a fitted centre
set should help most: with eight centres it matters where each one sits. This experiment compares one set of K centres
with one set of K centres, random training points against full-Lloyd k-means, for K in {8, 32, 128, 512}. The arms
``one-random`` and ``one-learned`` of :mod:`cbc.experiments.restarts` extend the curve to K = min(2720, n // 4).

Each arm is repeated with three independent centre sets per seed, because a single draw of eight points is noisy, and
the scores are averaged. Everything else (clustering space, triangle code, L2 read-out, selection, training subsample)
is as in ``restarts``.

Added after the confirmatory results were seen, so it is exploratory: it runs on the eight exploration sets and does
not enter the planned comparisons of ``reviews/analysis_plan.md``.
"""

from __future__ import annotations

import numpy as np

from .. import data
from ..stack import ClusterStackFeaturizer, cap_bank
from .common import cap_split, fit_eval_l2
from .restarts import _kmeans
from .soft_random import KS, _tri_code

REPEATS = 3


def tasks(cfg):
    c = cfg.get("budget", {})
    return [{"dataset": d, "seed": s} for d in c.get("datasets", []) for s in c.get("seeds", [0])]


def run(task, cfg):
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    seed = task["seed"]
    split = cap_split(data.split_dataset(ds, seed), seed)
    rng = np.random.default_rng(seed + 505)
    f = ClusterStackFeaturizer({}, pca_dim=cfg.get("pca_dim", 64), random_state=seed).fit(split.X_train)
    Ztr, Zte = f._space(split.X_train), f._space(split.X_test)
    n = len(Ztr)
    wide = bool(cfg.get("budget", {}).get("wide", False))
    rows = []
    for k in cap_bank({"kmeans": {"ks": KS}}, n)["kmeans"]["ks"]:
        for r in range(REPEATS):
            for arm, C in (("random", Ztr[rng.choice(n, k, replace=False)]), ("learned", _kmeans(Ztr, k, r, rng))):
                A, B = _tri_code(C, Ztr, Zte)
                rows.append({**fit_eval_l2(A, split.y_train, B, split, seed, wide=wide), "variant": f"{arm}-{k}", "k": k,
                             "repeat": r, "dataset": ds.name, "task": ds.task, "seed": seed, "n_train": n})
    return rows
