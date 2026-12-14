"""E14 (v4) - which graded code? Triangle, Gaussian and softmax codes around the same random centres.

A 2 x 2 design on one set of random centres (4 draws at each k in 8, 32, 128, 512, as in the RTC bank), read out
by the same L2 model with the shared selection protocol:

                        not normalised            normalised to sum to one within each centre set
  triangle shape        triangle (the RTC code)   triangle-norm
  Gaussian shape        gaussian                  softmax   (= Gaussian-mixture-style responsibilities)

Normalising tells how close a point is to each centre *relative to the others* and discards how far it is from all
of them; the Gaussian needs a bandwidth (a softmax temperature), which is chosen on the inner validation split from
the same grid for both Gaussian variants. The triangle code has no such parameter: its threshold is the point's own
mean distance to the centres.
"""

from __future__ import annotations

import numpy as np

from .. import data
from ..stack import ClusterStackFeaturizer, cap_bank
from .common import fit_eval_l2
from .soft_random import KS, MAX_TRAIN, _dist, _tri_code

N_DRAWS = 4
MULTS = [1 / 256, 1 / 64, 1 / 16, 1 / 4, 1.0]  # squared bandwidth as a multiple of the median squared distance
MULTS_WIDE = [1 / 256, 1 / 64, 1 / 16, 1 / 4, 1.0, 4.0]  # v6


def tasks(cfg):
    c = cfg["soft_activation"]
    return [{"dataset": d, "seed": s} for d in c["datasets"] for s in c["seeds"]]


def _norm(a):
    return a / np.maximum(a.sum(1, keepdims=True), 1e-12)


def _tri_norm_code(C, Ztr, Zte):
    a, b = _tri_code(C, Ztr, Zte)
    return _norm(a), _norm(b)


def _gauss_code(mult, normalise):
    def code(C, Ztr, Zte):
        Dtr, Dte = _dist(Ztr, C) ** 2, _dist(Zte, C) ** 2
        s2 = mult * (float(np.median(Dtr)) or 1.0)
        if normalise:  # softmax of -d^2 / (2 s^2), stabilised per row
            ltr, lte = -Dtr / (2 * s2), -Dte / (2 * s2)
            a, b = np.exp(ltr - ltr.max(1, keepdims=True)), np.exp(lte - lte.max(1, keepdims=True))
            return _norm(a).astype(np.float32), _norm(b).astype(np.float32)
        return np.exp(-Dtr / (2 * s2)).astype(np.float32), np.exp(-Dte / (2 * s2)).astype(np.float32)
    return code


def _codes(sets, code, Ztr, Zte):
    parts = [code(C, Ztr, Zte) for cs in sets for C in cs]
    return np.hstack([p[0] for p in parts]), np.hstack([p[1] for p in parts])


def run(task, cfg):
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    split = data.split_dataset(ds, task["seed"])
    seed = task["seed"]
    rng = np.random.default_rng(seed + 303)
    clf = split.task == "classification"
    if len(split.y_train) > MAX_TRAIN:  # the same subsample rule as soft_random
        from ..methods import _cap

        idx = _cap(split.y_train, MAX_TRAIN, seed, clf)
        split = data.Split(**{**split.__dict__, "X_train": split.X_train[idx], "y_train": split.y_train[idx]})
    f = ClusterStackFeaturizer({}, pca_dim=cfg.get("pca_dim", 64), random_state=seed).fit(split.X_train)
    Ztr, Zte = f._space(split.X_train), f._space(split.X_test)
    n = len(Ztr)
    ks = cap_bank({"kmeans": {"ks": KS}}, n)["kmeans"]["ks"]
    sets = [[Ztr[rng.choice(n, min(k, n), replace=False)] for k in ks] for _ in range(N_DRAWS)]
    rows = []
    wide = bool(cfg.get("soft_activation", {}).get("wide", False))

    def ev(name, A, B, **extra):
        r = fit_eval_l2(A, split.y_train, B, split, seed, wide=wide)
        rows.append({**r, "variant": name, **extra})
        return r

    ev("triangle", *_codes(sets, _tri_code, Ztr, Zte))
    ev("triangle-norm", *_codes(sets, _tri_norm_code, Ztr, Zte))
    for name, normalise in (("gaussian", False), ("softmax", True)):
        best = None
        for mult in (MULTS_WIDE if wide else MULTS):  # bandwidth / temperature chosen on the inner split (test-clean)
            A, B = _codes(sets, _gauss_code(mult, normalise), Ztr, Zte)
            r = fit_eval_l2(A, split.y_train, B, split, seed, wide=wide)
            if best is None or r["val_score"] > best[0]["val_score"]:
                best = (r, mult)
        rows.append({**best[0], "variant": name, "mult": best[1]})
    for r in rows:
        r.update(dataset=ds.name, task=ds.task, seed=seed, n_train=n, n_cols=int(sum(len(c) for cs in sets for c in cs)))
    return rows
