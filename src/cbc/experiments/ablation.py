"""E2 - ablations of the clustering bank (L2 head throughout).

The full bank is fit once per (dataset, seed); variants are obtained by
selecting column groups, so differences are attributable to *which partitions*
enter the linear model, not to clustering randomness.

Variants
  full            every family, every granularity
  only:<family>   a single family (all of its granularities)
  drop:<family>   leave-one-family-out
  coarse / fine   only blocks with k <= 32 / k >= 128 (k-indexed families)
  hard-only       only hard one-hot partitions (no triangle codes or GMM probabilities)
  soft-only       only graded codes (k-means triangle codes + GMM posteriors)
"""

from __future__ import annotations

from .. import data
from ..stack import ClusterStackFeaturizer
from .common import fit_eval_l2, select_columns

FAMS = ["kmeans", "kmeans-tri", "bisecting", "gmm", "ward", "spectral", "hdbscan", "birch", "rp-kmeans"]


def tasks(cfg):
    c = cfg["ablation"]
    return [{"dataset": d, "seed": s} for d in c["datasets"] for s in c["seeds"]]


def run(task, cfg):
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    split = data.split_dataset(ds, task["seed"])
    seed = task["seed"]
    f = ClusterStackFeaturizer(pca_dim=cfg.get("pca_dim", 64), random_state=seed).fit(split.X_train)
    Ftr, Fte = f.transform(split.X_train), f.transform(split.X_test)
    G = f.groups_
    variants = {"full": lambda g: True}
    for fam in FAMS:
        variants[f"only:{fam}"] = lambda g, fam=fam: g["family"] == fam
        variants[f"drop:{fam}"] = lambda g, fam=fam: g["family"] != fam
    variants["coarse"] = lambda g: g["k"] <= 32
    variants["fine"] = lambda g: g["k"] >= 128
    rows = []
    for name, keep in variants.items():
        A, B = select_columns(Ftr, G, keep), select_columns(Fte, G, keep)
        if A.shape[1] == 0:
            continue
        r = fit_eval_l2(A, split.y_train, B, split, seed)
        rows.append({**r, "variant": name})
    variants_hard = {"hard-only": lambda g: g["family"] not in ("kmeans-tri", "gmm"),
                     "soft-only": lambda g: g["family"] in ("kmeans-tri", "gmm")}
    for name, keep in variants_hard.items():
        r = fit_eval_l2(select_columns(Ftr, G, keep), split.y_train, select_columns(Fte, G, keep), split, seed)
        rows.append({**r, "variant": name})
    for r in rows:
        r.update(dataset=ds.name, task=ds.task, seed=seed)
    return rows
