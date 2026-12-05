"""E7 - does learning the partition matter? Learned clusterings vs random partitions of equal size.

Matched banks (same granularities k in {8, 32, 128, 512}, same number of partitions, L2 read-out):
  kmeans           k-means, 4 seeds per k                        (learned, hard)
  random-voronoi   Voronoi cells around random training points   (random, hard)
  random-trees     totally random trees with k leaves            (random, hard; axis-aligned cuts)
  kmeans-tri       soft triangle code around k-means centres     (learned, soft)
  random-tri       soft triangle code around random centres      (random, soft)
  scf              the full default bank                         (reference)
and the convergence of a random-Voronoi bank as M grows (k = 64): k_Pi / M -> random-partition kernel.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .. import data
from ..encoders import KMeansEncoder, RandomTreesEncoder, RandomVoronoiEncoder
from ..stack import ClusterStackFeaturizer, cap_bank
from .common import fit_eval_l2

KS = [8, 32, 128, 512]
DRAWS = 4
MS = [1, 4, 16, 64]


def tasks(cfg):
    c = cfg["random_partitions"]
    return [{"dataset": d, "seed": s} for d in c["datasets"] for s in c["seeds"]]



def _stack(blocks, fam):
    return sp.hstack([sp.csr_matrix(b.matrix) for b in blocks if b.family == fam], format="csr")


def run(task, cfg):
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    split = data.split_dataset(ds, task["seed"])
    seed = task["seed"]
    rng = np.random.default_rng(seed + 101)
    f = ClusterStackFeaturizer(pca_dim=cfg.get("pca_dim", 64), random_state=seed).fit(split.X_train)
    Ztr, Zte = f._space(split.X_train), f._space(split.X_test)
    ks = cap_bank({"kmeans": {"ks": KS}}, len(Ztr))["kmeans"]["ks"]
    km = KMeansEncoder(ks, seeds=list(range(DRAWS)), encoding="both", minibatch_above=10_000).fit(Ztr, rng)
    rv = RandomVoronoiEncoder(ks, n_draws=DRAWS, encoding="both").fit(Ztr, rng)
    rt = RandomTreesEncoder(ks, n_draws=DRAWS).fit(Ztr, rng)
    kmA, kmB = km.transform(Ztr), km.transform(Zte)
    rvA, rvB = rv.transform(Ztr), rv.transform(Zte)
    rtA, rtB = rt.transform(Ztr), rt.transform(Zte)
    banks = {
        "kmeans": (_stack(kmA, "kmeans"), _stack(kmB, "kmeans")),
        "random-voronoi": (_stack(rvA, "random-voronoi"), _stack(rvB, "random-voronoi")),
        "random-trees": (_stack(rtA, "random-trees"), _stack(rtB, "random-trees")),
        "kmeans-tri": (_stack(kmA, "kmeans-tri"), _stack(kmB, "kmeans-tri")),
        "random-tri": (_stack(rvA, "random-voronoi-tri"), _stack(rvB, "random-voronoi-tri")),
        "scf": (f.transform(split.X_train), f.transform(split.X_test)),
    }
    rows = []
    for name, (A, B) in banks.items():
        r = fit_eval_l2(A, split.y_train, B, split, seed)
        rows.append({**r, "bank": name, "M": None})
    # convergence in M at fixed k
    k = min(64, ks[-1])
    big = RandomVoronoiEncoder([k], n_draws=max(MS)).fit(Ztr, rng)
    Atr = [sp.csr_matrix(b.matrix) for b in big.transform(Ztr)]
    Ate = [sp.csr_matrix(b.matrix) for b in big.transform(Zte)]
    kmM = KMeansEncoder([k], seeds=list(range(max(MS))), minibatch_above=10_000).fit(Ztr, rng)
    Ktr = [sp.csr_matrix(b.matrix) for b in kmM.transform(Ztr)]
    Kte = [sp.csr_matrix(b.matrix) for b in kmM.transform(Zte)]
    for M in MS:
        for name, (P, Q) in (("random-voronoi", (Atr, Ate)), ("kmeans", (Ktr, Kte))):
            r = fit_eval_l2(sp.hstack(P[:M], format="csr"), split.y_train, sp.hstack(Q[:M], format="csr"), split, seed)
            rows.append({**r, "bank": f"{name}@k={k}", "M": M})
    for r in rows:
        r.update(dataset=ds.name, task=ds.task, seed=seed)
    return rows
