"""E14 (v4 review) - where the centres come from x how they are coded: a factorial control for the mechanism study.

Every arm uses about 2,720 centres (4 sets at each k in {8, 32, 128, 512}) in the SCF clustering space and the same
L2 read-out, on the training subsample of the soft_random study. Two factors:

  centres   random   - k training points drawn uniformly without replacement (RTC)
            learned  - full-Lloyd k-means, 4 restarts per k (LTC)
            box      - uniform in the axis-aligned bounding box of the training points (ignores the density)
            moments  - Gaussian with the training mean and covariance (matches two moments, not the shape)
  code      tri      - triangle code (per centre set, as RTC/LTC)
            rbf      - Gaussian code on the same centres, no whitening
            nys      - Gaussian kernel on the pooled 2,720 centres, whitened by their Gram matrix (a Nystrom map)

Gaussian bandwidths: squared bandwidth = mult x the median squared distance to the centres, mult chosen on the
inner validation split (test-clean), the grid of soft_random. tri-random vs tri-box/tri-moments asks whether
centres must follow the data; rbf vs nys isolates whitening; random vs learned under nys tests the Nystrom
literature's preference for k-means landmarks [Zhang et al. 2008] in this setting.
"""

from __future__ import annotations

import numpy as np

from .. import data
from ..encoders import KMeansEncoder
from ..stack import ClusterStackFeaturizer, cap_bank
from .common import fit_eval_l2
from .soft_random import FULL_LLOYD, KS, MAX_TRAIN, RBF_MULTS, _dist, _draws, _rbf_code, _stack, _tri_code

DRAWS = 4


def tasks(cfg):
    c = cfg["landmarks"]
    return [{"dataset": d, "seed": s} for d in c["datasets"] for s in c["seeds"]]


def _nystrom(mult):
    """Whitened Gaussian features on the pooled centres C: K_nm U diag(lambda^-1/2), as sklearn's Nystroem."""
    def code(C, Ztr, Zte):
        Dtr = _dist(Ztr, C) ** 2
        s2 = mult * (float(np.median(Dtr)) or 1.0)
        Kmm = np.exp(-_dist(C, C) ** 2 / (2 * s2))
        lam, U = np.linalg.eigh(Kmm)
        keep = lam > 1e-10 * lam.max()
        W = U[:, keep] / np.sqrt(lam[keep])
        return ((np.exp(-Dtr / (2 * s2)) @ W).astype(np.float32),
                (np.exp(-_dist(Zte, C) ** 2 / (2 * s2)) @ W).astype(np.float32))
    return code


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
    lo, hi = Ztr.min(0), Ztr.max(0)
    mu, cov = Ztr.mean(0), np.cov(Ztr, rowvar=False)

    centres = {
        "random": [[Ztr[rng.choice(n, min(k, n), replace=False)] for k in ks] for _ in range(DRAWS)],
        "box": [[rng.uniform(lo, hi, size=(k, Ztr.shape[1])).astype(np.float32) for k in ks] for _ in range(DRAWS)],
        "moments": [[rng.multivariate_normal(mu, cov, size=k, method="eigh").astype(np.float32) for k in ks]
                    for _ in range(DRAWS)],
    }
    km = KMeansEncoder(ks, seeds=list(range(DRAWS)), encoding="triangle", minibatch_above=FULL_LLOYD).fit(Ztr, rng)
    centres["learned"] = [[mdl.cluster_centers_.astype(np.float32) for k, s, mdl, _ in km.models if s == r]
                          for r in range(DRAWS)]

    rows = []

    def ev(src, code, A, B, **extra):
        r = fit_eval_l2(A, split.y_train, B, split, seed)
        rows.append({**r, "variant": f"{code}-{src}", "centres": src, "code": code, **extra})

    def best_of(src, code, make):
        best = None
        for mult in RBF_MULTS:
            A, B = make(mult)
            r = fit_eval_l2(A, split.y_train, B, split, seed)
            if best is None or r["val_score"] > best[0]["val_score"]:
                best = (r, mult)
        rows.append({**best[0], "variant": f"{code}-{src}", "centres": src, "code": code, "rbf_mult": best[1]})

    for src, sets in centres.items():
        ev(src, "tri", *_stack(_draws(sets, _tri_code, Ztr, Zte), DRAWS))
    for src in ("random", "learned"):
        sets = centres[src]
        best_of(src, "rbf", lambda m, s=sets: _stack(_draws(s, _rbf_code(m), Ztr, Zte), DRAWS))
        pooled = np.vstack([C for draw in sets for C in draw])
        best_of(src, "nys", lambda m, P=pooled: _nystrom(m)(P, Ztr, Zte))
    for r in rows:
        r.update(dataset=ds.name, task=ds.task, seed=seed, n_train=n)
    return rows
