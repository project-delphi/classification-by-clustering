"""E14 (v4 review, extended in v6) - where the centres come from x how they are coded.

Every arm uses about 2,720 centres (4 sets at each k in {8, 32, 128, 512}) in the SCF clustering space and the same
L2 read-out, on the training subsample of the soft_random study. Two factors:

  centres   random   - k training points drawn uniformly without replacement (RTC: centres from the law q)
            learned  - full-Lloyd k-means, 4 restarts per k (LTC)
            box      - uniform in the axis-aligned bounding box of the training points (ignores the density)
            moments  - Gaussian with the training mean and covariance (matches two moments, not the shape)
            a0, a05, akm, a2 (v6) - training points drawn with probability proportional to qhat^(alpha - 1), that is
                       from q^alpha: alpha = 0 (flat over the data), 1/2, d/(d+2) (the asymptotic density of optimal
                       quantiser points [Gersho 1979], d = estimated intrinsic dimension) and 2 (sharper than q).
                       qhat is a K-nearest-neighbour density estimate taken in the intrinsic dimension.
  code      tri      - triangle code (per centre set, as RTC/LTC)
            rbf      - Gaussian code on the same centres, no whitening
            nys      - Gaussian kernel on the pooled 2,720 centres, whitened by their Gram matrix (a Nystrom map)
            ntri (v6) - the triangle code's counterpart of nys: a Nystrom map of the random-triangle kernel kappa
                       (estimated by an independent reference code, 3 x the RTC width, on random training points) with
                       the tested centres as landmarks, K_LL^(-1/2) K_L(x). As for the Gaussian, the kernel is then
                       fixed and the centres enter only through the span of kappa(., l_j), with the RKHS norm as the
                       penalty. (Whitening a code by its own training covariance is not the analogue: with about as
                       many columns as rows it interpolates, and it failed badly in a pilot.)

Gaussian bandwidths: squared bandwidth = mult x the median squared distance to the centres, mult chosen on the
inner validation split (test-clean). tri-random vs tri-box/tri-moments asks whether centres must follow the data;
the q^alpha arms ask how sharply; rbf vs nys and tri vs ntri isolate whitening; random vs learned under nys tests the
Nystrom literature's preference for k-means landmarks [Zhang et al. 2008] in this setting.

Diagnostics (v6, one row per task): the estimated intrinsic dimension, and for each centre source the mean log
density at its centres relative to the training points, the share of centres beyond the 95th percentile of the
training points' distance to their mean, the spacing between centres of one set, and the per-block divisors of the
triangle code (its maximum activation on the first 5,000 training rows).
"""

from __future__ import annotations

import numpy as np

from .. import data
from ..encoders import KMeansEncoder, triangle
from ..stack import ClusterStackFeaturizer, cap_bank
from .common import fit_eval_l2
from .soft_random import (
    FULL_LLOYD,
    KS,
    MAX_TRAIN,
    RBF_MULTS,
    RBF_MULTS_WIDE,
    _dist,
    _draws,
    _rbf_code,
    _stack,
    _tri_code,
)

DRAWS = 4
K_NN = 10  # neighbours for the density and intrinsic-dimension estimates
ALPHAS = {"a0": 0.0, "a05": 0.5, "a2": 2.0}  # "akm" = d / (d + 2) is added per dataset


def tasks(cfg):
    """The eight exploration sets at every seed, plus (v6) the held-out sets at ``heldout_seeds``: the confirmatory
    check of the centre-law and whitening findings on data the exploration never saw."""
    c = cfg["landmarks"]
    out = [{"dataset": d, "seed": s} for d in c["datasets"] for s in c["seeds"]]
    return out + [{"dataset": d, "seed": s} for d in c.get("heldout", []) for s in c.get("heldout_seeds", [0])
                  if d not in c["datasets"]]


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


REF_DRAWS = 12  # reference code for the triangle kernel: 3 x the RTC width (8,160 columns)


def _ref_code(Ztr, ks, rng):
    """An independent random-triangle code, wide enough to stand in for its limit kernel kappa (Proposition 2)."""
    n = len(Ztr)
    sets = [[Ztr[rng.choice(n, min(k, n), replace=False)] for k in ks] for _ in range(REF_DRAWS)]
    return lambda Q: np.hstack([_tri_code(C, Ztr, Q)[1] for draw in sets for C in draw])


def _tri_nystrom(ref, L, Ztr, Zte, rel=1e-10):
    """Nystrom features of the reference triangle kernel with landmarks L: K_LL^(-1/2) [kappa(x, l_j)]_j."""
    TL = ref(L).astype(np.float64)
    lam, U = np.linalg.eigh(TL @ TL.T)
    keep = lam > rel * lam.max()
    W = (TL.T @ (U[:, keep] / np.sqrt(lam[keep]))).astype(np.float32)  # maps a reference code to the features
    return (ref(Ztr) @ W).astype(np.float32), (ref(Zte) @ W).astype(np.float32)


def _knn_radius(Z, Q, k=K_NN, exclude_self=False):
    """Distance from each row of Q to its k-th nearest row of Z (the row itself excluded when Q's rows are in Z)."""
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k + 1).fit(Z)
    d, _ = nn.kneighbors(Q)
    if exclude_self:
        return d[:, 1:]
    # centres that coincide with a training point (random draws) skip that point, others keep their k nearest
    self_hit = d[:, 0] <= 1e-9
    return np.where(self_hit[:, None], d[:, 1:], d[:, :-1])


def _intrinsic_dim(dk):
    """Levina-Bickel maximum-likelihood intrinsic dimension from sorted k-NN distances, pooled as MacKay and
    Ghahramani suggest (average the inverse estimates)."""
    T = np.maximum(dk, 1e-12)
    inv = np.log(T[:, -1:] / T[:, :-1]).mean(axis=1)
    inv = inv[np.isfinite(inv) & (inv > 0)]
    return float(1.0 / inv.mean()) if len(inv) else 1.0


def _alpha_sets(Ztr, ks, log_r, d_int, alpha, rng):
    """DRAWS sets of training points drawn with probability proportional to qhat^(alpha - 1) = r_K^(d (1 - alpha))."""
    lw = (1.0 - alpha) * d_int * log_r
    p = np.exp(np.clip(lw - lw.max(), -50.0, 0.0))
    p /= p.sum()
    n = len(Ztr)
    return [[Ztr[rng.choice(n, min(k, n), replace=False, p=p)] for k in ks] for _ in range(DRAWS)]


def _diagnostics(name, sets, Ztr, log_r_train, d_int, radius95, mu):
    pooled = np.vstack([C for draw in sets for C in draw])
    log_r = np.log(np.maximum(_knn_radius(Ztr, pooled)[:, -1], 1e-12))
    spacing = []
    for draw in sets:
        for C in draw:
            if len(C) > 1:
                D = _dist(C, C)
                np.fill_diagonal(D, np.inf)
                spacing.append(float(np.median(D.min(axis=1))))
    scales = [float(triangle(_dist(Ztr[:5000], C)).max()) for draw in sets for C in draw]
    return {"source": name,
            # mean log density at the centres minus at the training points (> 0: centres sit in denser regions)
            "rel_log_density": float(-d_int * (log_r.mean() - log_r_train.mean())),
            "peripheral": float((np.linalg.norm(pooled - mu, axis=1) > radius95).mean()),
            "spacing": float(np.mean(spacing)) if spacing else float("nan"),
            "scale": float(np.mean(scales))}


def run(task, cfg):
    wide = bool(cfg.get("landmarks", {}).get("wide", False))
    mults = RBF_MULTS_WIDE if wide else RBF_MULTS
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
    d_int = None
    if wide:  # the centre law q^alpha
        dk = _knn_radius(Ztr, Ztr, exclude_self=True)
        d_int = _intrinsic_dim(dk)
        log_r = np.log(np.maximum(dk[:, -1], 1e-12))
        alphas = {**ALPHAS, "akm": d_int / (d_int + 2.0)}
        for name in ("a0", "a05", "akm", "a2"):
            centres[name] = _alpha_sets(Ztr, ks, log_r, d_int, alphas[name], rng)

    ref = _ref_code(Ztr, ks, rng) if wide else None
    rows = []

    def ev(src, code, A, B, **extra):
        r = fit_eval_l2(A, split.y_train, B, split, seed, wide=wide)
        rows.append({**r, "variant": f"{code}-{src}", "centres": src, "code": code, **extra})

    def best_of(src, code, make):
        best = None
        for mult in mults:
            A, B = make(mult)
            r = fit_eval_l2(A, split.y_train, B, split, seed, wide=wide)
            if best is None or r["val_score"] > best[0]["val_score"]:
                best = (r, mult)
        rows.append({**best[0], "variant": f"{code}-{src}", "centres": src, "code": code, "rbf_mult": best[1]})
        return best[1]

    for src, sets in centres.items():
        ev(src, "tri", *_stack(_draws(sets, _tri_code, Ztr, Zte), DRAWS))
    for src in ("random", "learned"):
        sets = centres[src]
        best_of(src, "rbf", lambda m, s=sets: _stack(_draws(s, _rbf_code(m), Ztr, Zte), DRAWS))
        pooled = np.vstack([C for draw in sets for C in draw])
        best_of(src, "nys", lambda m, P=pooled: _nystrom(m)(P, Ztr, Zte))
    if wide:  # the whitened triangle code, for the centre laws at both ends and in between
        for src in ("random", "learned", "a0", "a2"):
            pooled = np.vstack([C for draw in centres[src] for C in draw])
            ev(src, "ntri", *_tri_nystrom(ref, pooled, Ztr, Zte))
    for r in rows:
        r.update(dataset=ds.name, task=ds.task, seed=seed, n_train=n)
    if wide:
        radius95 = float(np.quantile(np.linalg.norm(Ztr - mu, axis=1), 0.95))
        diag = [_diagnostics(src, sets, Ztr, log_r, d_int, radius95, mu) for src, sets in centres.items()]
        rows.append({"variant": "_diagnostics", "dataset": ds.name, "task": ds.task, "seed": seed, "n_train": n,
                     "d_int": d_int, "alpha_km": d_int / (d_int + 2.0), "diagnostics": diag})
    return rows
