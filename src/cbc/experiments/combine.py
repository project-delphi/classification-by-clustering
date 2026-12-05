"""E6 - combining clusterings: concatenation vs consensus vs crossed partitions.

One featuriser (the default bank) per (dataset, seed); every variant is built from its codes and read
out by the same L2 head, so differences come from *how* the partitions are combined.

  stack            the SCF code (concatenation)
  stack-hard       hard partitions only (the reference for the combination variants below)
  consensus        one co-association partition (k-means on the hard code), k = 256
  consensus-ladder consensus partitions at k = 16, 64, 256
  crossed          pairwise intersections of coarse (k <= 32) partitions from different families
  stack+crossed    stack-hard plus the crossed cells
  stack+consensus  stack-hard plus the consensus ladder (a two-level stack: clusters of codes)
"""

from __future__ import annotations

import scipy.sparse as sp

from .. import data
from ..combine import Consensus, Crossed, hard_labels
from ..stack import ClusterStackFeaturizer
from .common import fit_eval_l2, select_columns

SOFT = ("kmeans-tri", "gmm")


def tasks(cfg):
    c = cfg["combine"]
    return [{"dataset": d, "seed": s} for d in c["datasets"] for s in c["seeds"]]


def run(task, cfg):
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    split = data.split_dataset(ds, task["seed"])
    seed = task["seed"]
    f = ClusterStackFeaturizer(pca_dim=cfg.get("pca_dim", 64), random_state=seed).fit(split.X_train)
    Ftr, Fte = f.transform(split.X_train), f.transform(split.X_test)
    G = f.groups_
    hard = lambda g: g["family"] not in SOFT
    Htr, Hte = select_columns(Ftr, G, hard), select_columns(Fte, G, hard)

    lad = Consensus(ks=(16, 64, 256), seed=seed).fit(Htr)
    Ctr, Cte = lad.transform(Htr), lad.transform(Hte)
    coarse = lambda g: hard(g) and g["k"] <= 32
    fams = {g["tag"]: g["family"] for g in G if coarse(g)}
    cr = Crossed().fit(hard_labels(Ftr, G, coarse), fams)
    cat = lambda *A: sp.hstack(A, format="csr")
    variants = {"stack": (Ftr, Fte), "stack-hard": (Htr, Hte)}
    if Ctr:  # Consensus drops sizes with k >= n/4, so tiny training sets may have none
        last = [(t, m) for t, m in Ctr if t.endswith("=256")] or Ctr[-1:]
        last_te = [m for t, m in Cte if t == last[0][0]]
        variants["consensus"] = (last[0][1], last_te[0])
        variants["consensus-ladder"] = (cat(*[m for _, m in Ctr]), cat(*[m for _, m in Cte]))
    if cr.pairs:  # a bank with a single coarse family has nothing to cross
        Xtr = cat(*[m for _, m in cr.transform(hard_labels(Ftr, G, coarse))])
        Xte = cat(*[m for _, m in cr.transform(hard_labels(Fte, G, coarse))])
        variants["crossed"] = (Xtr, Xte)
        variants["stack+crossed"] = (cat(Htr, Xtr), cat(Hte, Xte))
    if Ctr:
        variants["stack+consensus"] = (cat(Htr, *[m for _, m in Ctr]), cat(Hte, *[m for _, m in Cte]))
    rows = []
    for name, (A, B) in variants.items():
        r = fit_eval_l2(A, split.y_train, B, split, seed)
        rows.append({**r, "variant": name, "n_pairs": len(cr.pairs)})
    for r in rows:
        r.update(dataset=ds.name, task=ds.task, seed=seed)
    return rows
