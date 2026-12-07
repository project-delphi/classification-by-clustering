"""E11 - feature-set extensions: axis-aware clusterings, and cluster codes next to the raw inputs.

The default bank clusters a rotated (PCA) space, so every feature enters every distance. Two families
cluster original features instead (``encoders.MarginalEncoder``: each graded feature alone, giving an
additive model; ``encoders.AxisSubspaceEncoder``: random triples of features, giving low-order
interactions). The extended bank is fit once per (dataset, seed). Since its first eight families draw
the same random numbers as the default bank, the "scf" variant reproduces the benchmark's code exactly,
and every other variant is a choice of column blocks, so differences come from *which* blocks enter
the read-out. L2 read-out throughout.

  scf            default bank (= benchmark SCF + L2)
  scf+marginal   + per-feature 1-D k-means bins
  scf+subspace   + k-means on random feature triples
  extended       + both
  marginal       per-feature bins alone (an additive model: no clustering of whole points)
  raw+marginal   raw inputs + bins (a linear model plus per-feature steps)
  extended+raw   everything, plus the raw inputs
"""

from __future__ import annotations

import time

import scipy.sparse as sp

from .. import data
from ..stack import EXTENDED_BANK, ClusterStackFeaturizer
from .common import fit_eval_l2, select_columns

AXIS = ("marginal", "subspace")
VARIANTS = {
    "scf": lambda g: g["family"] not in AXIS,
    "scf+marginal": lambda g: g["family"] != "subspace",
    "scf+subspace": lambda g: g["family"] != "marginal",
    "extended": lambda g: True,
    "marginal": lambda g: g["family"] == "marginal",
}
WITH_RAW = {"raw+marginal": "marginal", "extended+raw": "extended"}


def tasks(cfg):
    c = cfg["extensions"]
    out = []
    for name in c["datasets"]:
        spec = data.REGISTRY[name]
        small = spec.difficulty == "easy" or name in cfg["benchmark"].get("small", [])
        for s in c["seeds_small"] if small else c["seeds"]:
            out.append({"dataset": name, "seed": s})
    return out


def run(task, cfg):
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    split = data.split_dataset(ds, task["seed"])
    seed = task["seed"]
    t = time.perf_counter()
    f = ClusterStackFeaturizer(EXTENDED_BANK, pca_dim=cfg.get("pca_dim", 64), random_state=seed).fit(split.X_train)
    Ftr, Fte = f.transform(split.X_train), f.transform(split.X_test)
    fs = time.perf_counter() - t
    G = f.groups_
    raw = lambda X: sp.csr_matrix(X / 3.0)  # noqa: E731 - same scaling as SCF+raw in the benchmark
    rows = []
    for name, keep in VARIANTS.items():
        A, B = select_columns(Ftr, G, keep), select_columns(Fte, G, keep)
        if A.shape[1] == 0:
            continue
        rows.append({**fit_eval_l2(A, split.y_train, B, split, seed), "variant": name})
        for rname, base in WITH_RAW.items():
            if base == name:
                A2 = sp.hstack([A, raw(split.X_train)], format="csr")
                B2 = sp.hstack([B, raw(split.X_test)], format="csr")
                rows.append({**fit_eval_l2(A2, split.y_train, B2, split, seed), "variant": rname})
    widths = {fam: int(sum(g["stop"] - g["start"] for g in G if g["family"] == fam)) for fam in AXIS}
    for r in rows:
        r.update(dataset=ds.name, task=ds.task, seed=seed, domain=ds.domain, n_train=len(split.y_train),
                 d=int(ds.X.shape[1]), feat_seconds=fs, axis_columns=widths,
                 family_seconds={k: float(v) for k, v in f.fit_seconds_.items()})
    return rows

