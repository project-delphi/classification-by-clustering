"""E10 - granularity: does the number of cells k matter, and can it be chosen like a hyper-parameter?

Two sweeps per (dataset, seed), L2 read-out throughout, in the same PCA space as the benchmark:

  kmeans_k   one k-means partition with k in KS (capped at n_train / 4): the classic "pick k" question
  scf_scale  the whole default bank with every family's k multiplied by s in SCALES (s = 1 is SCF)

Every row carries the read-out's inner-validation score, so the report can also score "k chosen on
validation" (for one k-means, and for the bank's scale) without touching the test split: selection uses
the same 80/20 split of the training rows that tunes C, so it is test-clean.
"""

from __future__ import annotations

import time

from sklearn.cluster import KMeans, MiniBatchKMeans

from .. import data
from ..encoders import onehot
from ..stack import DEFAULT_BANK, ClusterStackFeaturizer, scale_bank
from .common import fit_eval_l2

KS = [2, 8, 32, 128, 512, 2048]
SCALES = [0.25, 0.5, 1.0, 2.0]


def tasks(cfg):
    c = cfg["granularity"]
    return [{"dataset": d, "seed": s} for d in c["datasets"] for s in c["seeds"]]


def run(task, cfg):
    c = cfg["granularity"]
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    split = data.split_dataset(ds, task["seed"])
    seed, n = task["seed"], len(split.y_train)
    rows = []
    base = None
    for s in c.get("scales", SCALES):
        t = time.perf_counter()
        f = ClusterStackFeaturizer(scale_bank(DEFAULT_BANK, s), pca_dim=cfg.get("pca_dim", 64),
                                   random_state=seed).fit(split.X_train)
        Ftr, Fte = f.transform(split.X_train), f.transform(split.X_test)
        fs = time.perf_counter() - t
        r = fit_eval_l2(Ftr, split.y_train, Fte, split, seed)
        rows.append({**r, "method": "scf_scale", "scale": s, "k": None, "feat_seconds": fs})
        if s == 1.0 or base is None:
            base = f
    Z = base._space  # the benchmark's clustering space (PCA to 64 dims when wider)
    Ztr, Zte = Z(split.X_train), Z(split.X_test)
    for k in c.get("ks", KS):
        if k > max(2, n // 4):
            continue
        t = time.perf_counter()
        km = (MiniBatchKMeans(k, batch_size=4096, n_init=3, random_state=seed) if n > 20_000
              else KMeans(k, n_init=1, random_state=seed)).fit(Ztr)
        Ftr, Fte = onehot(km.predict(Ztr), k), onehot(km.predict(Zte), k)
        fs = time.perf_counter() - t
        r = fit_eval_l2(Ftr, split.y_train, Fte, split, seed)
        rows.append({**r, "method": "kmeans_k", "k": k, "scale": None, "feat_seconds": fs})
    for r in rows:
        r.update(dataset=ds.name, task=ds.task, seed=seed, n_train=n, domain=ds.domain)
    return rows
