"""E3 - how does accuracy scale with the number of stacked partitions M?

Three ways of growing the stack, each with an L2 read-out:
  homogeneous   M k-means partitions, fixed k, different seeds (pure re-randomisation)
  multiscale    k-means at M granularities, k in a geometric ladder
  heterogeneous the SCF bank, families added one at a time in a fixed order
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .. import data
from ..encoders import KMeansEncoder
from ..stack import ClusterStackFeaturizer
from .common import fit_eval_l2, select_columns

ORDER = ["kmeans", "kmeans-tri", "gmm", "bisecting", "ward", "birch", "spectral", "hdbscan", "rp-kmeans"]


def tasks(cfg):
    c = cfg["scaling"]
    return [{"dataset": d, "seed": s} for d in c["datasets"] for s in c["seeds"]]


def run(task, cfg):
    c = cfg["scaling"]
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    split = data.split_dataset(ds, task["seed"])
    seed = task["seed"]
    rng = np.random.default_rng(seed)
    f = ClusterStackFeaturizer(pca_dim=cfg.get("pca_dim", 64), random_state=seed).fit(split.X_train)
    Z = f._space
    rows = []
    k = c.get("k", 64)
    Ms = c["Ms"]
    hom = KMeansEncoder([k], seeds=list(range(max(Ms))), minibatch_above=10_000).fit(Z(split.X_train), rng)
    Htr = [b.matrix for b in hom.transform(Z(split.X_train))]
    Hte = [b.matrix for b in hom.transform(Z(split.X_test))]
    for M in Ms:
        r = fit_eval_l2(sp.hstack(Htr[:M], format="csr"), split.y_train, sp.hstack(Hte[:M], format="csr"), split, seed)
        rows.append({**r, "mode": "homogeneous", "M": M})
    ladder = [4, 8, 16, 32, 64, 128, 256, 512]
    ladder = [kk for kk in ladder if kk <= len(split.y_train) // 4]
    ms = KMeansEncoder(ladder, minibatch_above=10_000).fit(Z(split.X_train), rng)
    Mtr = [b.matrix for b in ms.transform(Z(split.X_train))]
    Mte = [b.matrix for b in ms.transform(Z(split.X_test))]
    for M in range(1, len(ladder) + 1):
        r = fit_eval_l2(sp.hstack(Mtr[:M], format="csr"), split.y_train, sp.hstack(Mte[:M], format="csr"), split, seed)
        rows.append({**r, "mode": "multiscale", "M": M})
    Ftr, Fte = f.transform(split.X_train), f.transform(split.X_test)
    for i in range(1, len(ORDER) + 1):
        fams = set(ORDER[:i])
        keep = lambda g: g["family"] in fams
        A = select_columns(Ftr, f.groups_, keep)
        n_blocks = sum(keep(g) for g in f.groups_)
        r = fit_eval_l2(A, split.y_train, select_columns(Fte, f.groups_, keep), split, seed)
        rows.append({**r, "mode": "heterogeneous", "M": n_blocks, "families": i, "last_family": ORDER[i - 1]})
    for r in rows:
        r.update(dataset=ds.name, task=ds.task, seed=seed)
    return rows
