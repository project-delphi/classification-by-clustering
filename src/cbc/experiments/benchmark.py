"""E1 - main benchmark: every method on every dataset, repeated splits.

Each (dataset, seed) has two parts, run as separate tasks:
  main   the v1 methods (SCF variants and the linear, k-means, RFF, kNN, RF and GBDT baselines);
         its task key is unchanged from v1, so existing results are reused
  extra  methods added in v2 (RBF SVM, SCF + linear SVM, MLP)
  rsc    v4: random triangle codes (RTC, RTC-local) and a Nystrom-RBF control
  modern v4: pre-tuned CatBoost, RealMLP and TabM (needs the "modern" dependency group)
  tabpfn v4: TabPFN (needs licensed weights, fetched once with scripts/fetch_tabpfn_weights.py)
  controls v4: learned triangle codes (LTC, the like-for-like control for RTC) and linear L2 on the PCA space
  wide_*  v6 (review): every L2 read-out and kernel baseline again under the wide protocol (nine-value penalty paths,
          data-scaled bandwidths), plus the scaling controls for RTC vs LTC. Split by code bank so that one worker
          holds one code. Rows carry grid="wide"; the report uses them in place of the v4/v5 rows of the same method
          and keeps those for the grid-sensitivity table.
  tabicl  v6: TabICL, an open-weights in-context classifier (needs the "modern" dependency group)
"""

from __future__ import annotations

import time

from .. import data
from ..methods import (
    BASELINES,
    CONTROL_METHODS,
    EXTRA_METHODS,
    MODERN_METHODS,
    RSC_METHODS,
    SCF_METHODS,
    TABICL_METHODS,
    TABPFN_METHODS,
    FeatureCache,
    run_method,
)

WIDE_PARTS = {
    # the -local variant last: its (sparse) code joins the cache, and the scaling controls need a copy of the base code
    "wide_rtc": ["rsc_l2", "rsc_l2_std", "rsc_l2_fro", "nystrom_l2", "rsc_local_l2"],
    "wide_ltc": ["kmtri_l2", "kmtri_l2_std", "kmtri_l2_fro", "linear_pca_l2"],
    "wide_scf": ["scf_l2", "scf_raw_l2", "scf_local_l2", "linear_l2", "kmeans_l2", "rff_l2"],
}
PARTS = {"main": SCF_METHODS + BASELINES, "extra": EXTRA_METHODS, "rsc": RSC_METHODS, "modern": MODERN_METHODS,
         "tabpfn": TABPFN_METHODS, "controls": CONTROL_METHODS, "tabicl": TABICL_METHODS, **WIDE_PARTS}
DEFAULT_PARTS = ["main", "extra"]  # the v4 parts are opt-in per config ("parts"), as they need extra dependencies


def tasks(cfg):
    c = cfg["benchmark"]
    # a part whose methods the config filters out entirely is skipped: an empty result file would
    # otherwise mark it as done for every later run
    parts = [p for p in c.get("parts", DEFAULT_PARTS) if "methods" not in c or set(c["methods"]) & set(PARTS[p])]
    out = []
    for name in c["datasets"]:
        ds = data.REGISTRY[name]
        seeds = c["seeds_small"] if ds.difficulty == "easy" or name in c.get("small", []) else c["seeds"]
        for s in seeds:
            for part in parts:
                out.append({"dataset": name, "seed": s} if part == "main" else {"dataset": name, "seed": s, "part": part})
    return out


def run(task, cfg):
    c = cfg["benchmark"]
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    sp = data.split_dataset(ds, task["seed"])
    part = task.get("part", "main")
    methods = [m for m in c.get("methods", PARTS[part]) if m in PARTS[part]]
    wide = part in WIDE_PARTS
    cache = FeatureCache(pca_dim=cfg.get("pca_dim", 64), dense=wide)
    rows = []
    for m in methods:
        t = time.perf_counter()
        r = run_method(m, sp, task["seed"], cache, rf_jobs=cfg.get("threads_per_worker", 2), wide=wide)
        r.update(method=m, grid="wide" if wide else "narrow", part=part, dataset=ds.name, task=ds.task,
                 difficulty=ds.difficulty, seed=task["seed"],
                 n_train=len(sp.y_train), n_test=len(sp.y_test), d=ds.X.shape[1],
                 n_classes=ds.n_classes, wall_seconds=time.perf_counter() - t, fingerprint=ds.fingerprint(),
                 domain=ds.domain)
        rows.append(r)
    return rows
