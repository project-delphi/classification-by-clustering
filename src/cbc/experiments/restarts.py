"""E19 (post hoc) - does k-means lose because its centres are learned, or because its restarts repeat each other?

RTC and LTC both spend 2,720 columns on four centre sets at each k in {8, 32, 128, 512}. RTC's four sets are
independent draws; LTC's are four k-means runs on the same data, which find nearly the same centres (Figure 3c of the
paper). So the comparison mixes two things: where one set of centres sits, and how much the four sets repeat each
other. Two controls separate them. Every arm is a triangle code in the SCF clustering space, read out by the same L2
model under the shared selection protocol, on the training subsample of ``soft_random``.

  random@4, learned@4   RTC and LTC (the reference arms)
  one-random            one set of k* = min(2720, n // 4) random training points      (no repeats to waste columns on)
  one-learned           one full-Lloyd k-means with the same k*
  sub{s}@4              four sets at each k, each from k-means fitted to its own random subsample of s * k training
                        points, s in {2, 8, 32}. At s = 1 k-means returns the subsample itself, which is random@4; when
                        s * k reaches n it is learned@4. So s turns the amount of clustering up from none to full.

If the repeats are the cause, one-learned ties with one-random, and the deficit along s grows as the sets become alike.
If learned centres are worse in themselves, one-learned loses too.

Diagnostics on 2,000 training points: the principal directions that hold 99% of the stacked code's variance, and the
mean centred alignment between the kernels of two of the four sets (1 = the sets repeat each other).

Added after the confirmatory results were seen, so it is exploratory: it runs on the eight exploration sets and does
not enter the planned comparisons of ``reviews/analysis_plan.md``.
"""

from __future__ import annotations

import numpy as np

from .. import data
from ..encoders import KMeansEncoder
from ..stack import ClusterStackFeaturizer, cap_bank
from .common import cap_split, fit_eval_l2
from .soft_random import FULL_LLOYD, KS, N_DIAG, TOTAL, _align, _centred_gram, _draws, _rank99, _stack, _tri_code

DRAWS = 4
SUBS = [2, 8, 32]  # training points per centre in the subsample each k-means sees


def tasks(cfg):
    c = cfg.get("restarts", {})
    return [{"dataset": d, "seed": s} for d in c.get("datasets", []) for s in c.get("seeds", [0])]


def _kmeans(Z, k, seed, rng):
    e = KMeansEncoder([k], seeds=[seed], encoding="triangle", minibatch_above=FULL_LLOYD).fit(Z, rng)
    return e.models[0][2].cluster_centers_.astype(np.float32)


def centre_sets(Ztr, ks, rng):
    """Every arm's centres: {arm: list (one per draw) of lists of centre arrays}."""
    n = len(Ztr)

    def rand(k):
        return Ztr[rng.choice(n, min(k, n), replace=False)]

    arms = {"random@4": [[rand(k) for k in ks] for _ in range(DRAWS)],
            "learned@4": [[_kmeans(Ztr, k, r, rng) for k in ks] for r in range(DRAWS)]}
    for s in SUBS:
        arms[f"sub{s}@4"] = [[_kmeans(rand(s * k), k, r, rng) for k in ks] for r in range(DRAWS)]
    k_one = min(TOTAL, n // 4)
    arms["one-random"] = [[rand(k_one)]]
    arms["one-learned"] = [[_kmeans(Ztr, k_one, 0, rng)]]
    return arms


def run(task, cfg):
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    seed = task["seed"]
    split = cap_split(data.split_dataset(ds, seed), seed)
    rng = np.random.default_rng(seed + 404)
    f = ClusterStackFeaturizer({}, pca_dim=cfg.get("pca_dim", 64), random_state=seed).fit(split.X_train)
    Ztr, Zte = f._space(split.X_train), f._space(split.X_test)
    n = len(Ztr)
    ks = cap_bank({"kmeans": {"ks": KS}}, n)["kmeans"]["ks"]
    wide = bool(cfg.get("restarts", {}).get("wide", False))
    arms = centre_sets(Ztr, ks, rng)
    sub = rng.choice(n, min(N_DIAG, n), replace=False)
    rows = []
    for name, sets in arms.items():
        d = _draws(sets, _tri_code, Ztr, Zte)
        A, B = _stack(d, len(d))
        r = fit_eval_l2(A, split.y_train, B, split, seed, wide=wide)
        grams = [_centred_gram(x[0][sub]) for x in d]
        pairs = [_align(grams[i], grams[j]) for i in range(len(d)) for j in range(i + 1, len(d))]
        rows.append({**r, "variant": name, "n_cols": int(A.shape[1]), "rank99": _rank99(A[sub]),
                     "alignment": float(np.mean(pairs)) if pairs else None})
    for r in rows:
        r.update(dataset=ds.name, task=ds.task, seed=seed, n_train=n)
    return rows
