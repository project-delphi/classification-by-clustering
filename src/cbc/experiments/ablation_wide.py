"""E20 - the ablation's main contrast again, under the wide protocol.

The ablation (E2) ran on the first protocol: five penalties, L-BFGS at tolerance 1e-4. The paper's statement that the
triangle code of k-means carries the bank rests on three of its 22 variants, so those three are rerun here with the
nine-value penalty path and converged fits that the benchmark uses:

  full                 the whole bank
  only:kmeans-tri      the k-means triangle code alone
  drop:kmeans-tri      the bank without it

The bank is fitted once per (dataset, seed), exactly as in E2, so the variants differ only in the read-out's columns.

Added after the confirmatory results were seen, so it is post hoc and exploratory: it runs on six of the eight
exploration sets and does not enter the planned comparisons of ``reviews/analysis_plan.md``.
"""

from __future__ import annotations

from .. import data
from ..stack import ClusterStackFeaturizer
from .common import fit_eval_l2, select_columns

VARIANTS = {"full": lambda g: True,
            "only:kmeans-tri": lambda g: g["family"] == "kmeans-tri",
            "drop:kmeans-tri": lambda g: g["family"] != "kmeans-tri"}


def tasks(cfg):
    c = cfg.get("ablation_wide", {})
    return [{"dataset": d, "seed": s} for d in c.get("datasets", []) for s in c.get("seeds", [0])]


def run(task, cfg):
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    seed = task["seed"]
    wide = bool(cfg.get("ablation_wide", {}).get("wide", True))
    split = data.split_dataset(ds, seed)
    f = ClusterStackFeaturizer(pca_dim=cfg.get("pca_dim", 64), random_state=seed).fit(split.X_train)
    Ftr, Fte = f.transform(split.X_train), f.transform(split.X_test)
    rows = []
    for name, keep in VARIANTS.items():
        r = fit_eval_l2(select_columns(Ftr, f.groups_, keep), split.y_train, select_columns(Fte, f.groups_, keep),
                        split, seed, wide=wide)
        rows.append({**r, "variant": name, "dataset": ds.name, "task": ds.task, "seed": seed})
    return rows
