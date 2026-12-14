"""E16 (v6, review) - a designed simulation: when should the centres of a triangle code follow the data?

Ridge on a code whose centres are drawn from a law Q is the posterior mean of a Gaussian process whose prior
covariance is, for many centres, E_{c ~ Q}[s(x, c) s(x', c)] (Section 4). The centre law is then a prior
hyper-parameter: it decides where the prior puts amplitude. Centres drawn from the data law q put it where the data,
and hence most test points, are dense; centres from a flatter law q^alpha (alpha < 1; optimal quantiser points have
alpha = d / (d + 2) [Gersho 1979]) spread it towards the tails, and alpha > 1 concentrates it further. The
formulation predicts that random centres (alpha = 1) beat flatter laws when the signal sits where the data are dense
and lose when it sits in the tails, by more when the density is heterogeneous, and that whitening (a Nystrom map of
the same kernel) removes most of the dependence on the centre law.

Design: 2 x 2 x 2 settings, each with several seeds.
  d        intrinsic dimension 2 or 8, embedded linearly in 16 ambient dimensions with small isotropic noise
  density  homogeneous, z ~ N(0, I); or heterogeneous, a dense core 0.8 N(0, 0.3^2 I) + a diffuse halo 0.2 N(0, I)
  signal   core: g(z) exp(-(|z| / r0)^2); tail: g(z) (1 - exp(-(|z| / r0)^2)); r0 = median |z| under q and
           g(z) = sin(w z_1) + cos(w z_2), with w = 3 / 0.3 for a core signal on the heterogeneous density (so it varies
           at the core's scale) and w = 3 otherwise
  noise    Gaussian, standard deviation 0.3 x the signal's
Arms (2,720 centres: 4 sets at each k in {8, 32, 128, 512}, ridge read-out on the wide path):
  tri-a{alpha}   triangle code, centres drawn from q^alpha by weighting a large pool from q with the *true* density
  tri-learned    triangle code around full-Lloyd k-means centres (4 restarts per k) of the training inputs
  ntri-*         the Nystrom-whitened triangle code (landmarks.py) for alpha in {0, 1} and k-means landmarks
  nys-*          Gaussian Nystrom map (bandwidth chosen on the inner split) on alpha = 1 and k-means landmarks
Score: test R^2 on fresh draws from q.
"""

from __future__ import annotations

import numpy as np

from .. import data
from ..encoders import KMeansEncoder
from .common import fit_eval_l2
from .landmarks import _nystrom, _tri_nystrom
from .soft_random import FULL_LLOYD, KS, RBF_MULTS_WIDE, _draws, _stack, _tri_code

D_AMB = 16
N_TRAIN, N_TEST, N_POOL = 3000, 3000, 30000
DRAWS = 4
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
CORE_FRAC, CORE_SCALE = 0.8, 0.3
SETTINGS = [(d, dens, sig) for d in (2, 8) for dens in ("homogeneous", "heterogeneous") for sig in ("core", "tail")]


def tasks(cfg):
    c = cfg["simulation"]
    dims = c.get("dims", [2, 8])  # smoke runs keep only d = 2
    return [{"d": d, "density": dens, "signal": sig, "seed": s} for d, dens, sig in SETTINGS if d in dims
            for s in c["seeds"]]


def _sample_z(n, d, density, rng):
    z = rng.standard_normal((n, d))
    if density == "heterogeneous":
        z[rng.random(n) < CORE_FRAC] *= CORE_SCALE
    return z


def _log_q(z, density):
    """Log density of z up to a constant."""
    d, r2 = z.shape[1], (z * z).sum(1)
    if density == "homogeneous":
        return -0.5 * r2
    core = np.log(CORE_FRAC) - d * np.log(CORE_SCALE) - 0.5 * r2 / CORE_SCALE ** 2
    halo = np.log(1 - CORE_FRAC) - 0.5 * r2
    return np.logaddexp(core, halo)


def _signal(z, density, signal, r0):
    w = 3.0 / CORE_SCALE if (density == "heterogeneous" and signal == "core") else 3.0
    g = np.sin(w * z[:, 0]) + np.cos(w * z[:, 1])
    bump = np.exp(-(np.linalg.norm(z, axis=1) / r0) ** 2)
    return g * (bump if signal == "core" else 1.0 - bump)


def _draw_alpha(pool, logq, alpha, ks, rng):
    """DRAWS centre sets from q^alpha: pool points from q, re-weighted by q^(alpha - 1), drawn without replacement."""
    lw = (alpha - 1.0) * logq
    p = np.exp(np.clip(lw - lw.max(), -50.0, 0.0))
    p /= p.sum()
    return [[pool[rng.choice(len(pool), k, replace=False, p=p)] for k in ks] for _ in range(DRAWS)]


def run(task, cfg):
    d, density, signal, seed = task["d"], task["density"], task["signal"], task["seed"]
    n_tr = int(cfg.get("simulation", {}).get("n_train", N_TRAIN))  # smoke runs shrink the study; default 3000
    n_te, n_pool = n_tr * N_TEST // N_TRAIN, n_tr * N_POOL // N_TRAIN
    rng = np.random.default_rng(10_000 + 97 * seed + 7 * d + (density == "heterogeneous") + 2 * (signal == "tail"))
    A = np.linalg.qr(rng.standard_normal((D_AMB, d)))[0]  # orthonormal embedding

    def embed(z):
        return z @ A.T + 0.05 * rng.standard_normal((len(z), D_AMB))

    z_tr, z_te, z_pool = (_sample_z(n, d, density, rng) for n in (n_tr, n_te, n_pool))
    r0 = float(np.median(np.linalg.norm(z_pool, axis=1)))
    f_tr, f_te = _signal(z_tr, density, signal, r0), _signal(z_te, density, signal, r0)
    sd = float(f_tr.std()) or 1.0
    y_tr = f_tr + 0.3 * sd * rng.standard_normal(n_tr)
    y_te = f_te + 0.3 * sd * rng.standard_normal(n_te)
    X_tr, X_te, X_pool = embed(z_tr), embed(z_te), embed(z_pool)
    mu, sc = X_tr.mean(0), X_tr.std(0)
    Ztr, Zte, Zpool = ((X - mu) / sc for X in (X_tr, X_te, X_pool))
    Ztr, Zte, Zpool = (np.ascontiguousarray(Z, dtype=np.float32) for Z in (Ztr, Zte, Zpool))
    m, s = float(y_tr.mean()), float(y_tr.std() or 1.0)
    split = data.Split(Ztr, Zte, (y_tr - m) / s, (y_te - m) / s, "regression", m, s, "r2")

    logq = _log_q(z_pool, density)
    centres = {f"a{a:g}": _draw_alpha(Zpool, logq, a, KS, rng) for a in ALPHAS}
    km = KMeansEncoder(KS, seeds=list(range(DRAWS)), encoding="triangle", minibatch_above=FULL_LLOYD).fit(Ztr, rng)
    centres["learned"] = [[mdl.cluster_centers_.astype(np.float32) for k, s_, mdl, _ in km.models if s_ == r]
                          for r in range(DRAWS)]
    # reference code for the triangle kernel: random training points, 3 x the width
    ref_sets = [[Ztr[rng.choice(n_tr, k, replace=False)] for k in KS] for _ in range(3 * DRAWS)]

    def ref(Q):
        return np.hstack([_tri_code(C, Ztr, Q)[1] for draw in ref_sets for C in draw])

    rows = []

    def ev(variant, code, src, Atr, Ate, **extra):
        r = fit_eval_l2(Atr, split.y_train, Ate, split, seed, wide=True)
        rows.append({**r, "variant": variant, "code": code, "centres": src, **extra})

    for src, sets in centres.items():
        ev(f"tri-{src}", "tri", src, *_stack(_draws(sets, _tri_code, Ztr, Zte), DRAWS))
    for src in ("a0", "a1", "learned"):
        pooled = np.vstack([C for draw in centres[src] for C in draw])
        ev(f"ntri-{src}", "ntri", src, *_tri_nystrom(ref, pooled, Ztr, Zte))
    for src in ("a1", "learned"):
        pooled = np.vstack([C for draw in centres[src] for C in draw])
        best = None
        for mult in RBF_MULTS_WIDE:
            Atr, Ate = _nystrom(mult)(pooled, Ztr, Zte)
            r = fit_eval_l2(Atr, split.y_train, Ate, split, seed, wide=True)
            if best is None or r["val_score"] > best[0]["val_score"]:
                best = (r, mult)
        rows.append({**best[0], "variant": f"nys-{src}", "code": "nys", "centres": src, "rbf_mult": best[1]})
    for r in rows:
        r.update(d=d, density=density, signal=signal, seed=seed, alpha_km=d / (d + 2.0), n_train=n_tr)
    return rows
