"""E17 (v6, review) - a numerical check of Proposition 2(iii): how fast does the triangle kernel at k cells approach
its limit kappa_Q?

On a real dataset (in the 64-d space every code is built in) we take n points x_1..x_n, the centre law Q = uniform
on the training inputs, the limit kernel K_Q[i, j] = E_c[s(x_i, c) s(x_j, c)] computed exactly over the training
inputs, and for each k the Monte Carlo mean K_bar_k of R independent draws of k^{-1} T T^T (T: the n x k triangle code
of one draw, centres drawn with replacement, so the proposition applies exactly). The squared bias
||E K_k - K_Q||_F^2 is estimated without the Monte Carlo noise as ||K_bar_k - K_Q||_F^2 - (1/R) sum_ij Var_r(G_r[i, j]).
Prediction: the bias falls as 1/k (slope -1 on log-log axes), faster than the 1/sqrt(k) of the distribution-free bound.
"""

from __future__ import annotations

import numpy as np

from .. import data
from ..encoders import triangle
from ..stack import ClusterStackFeaturizer
from .soft_random import _dist

KS = [2, 4, 8, 16, 32, 64, 128, 256, 512]
N_POINTS = 150      # points whose Gram matrix is checked
N_REF = 4000        # training inputs that define Q (a subsample on larger sets)
DRAWS = 3000        # Monte Carlo draws per k


def tasks(cfg):
    c = cfg.get("kernel_bias", {})
    return [{"dataset": d, "seed": s} for d in c.get("datasets", []) for s in c.get("seeds", [0])]


def run(task, cfg):
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    split = data.split_dataset(ds, task["seed"])
    rng = np.random.default_rng(task["seed"] + 77)
    f = ClusterStackFeaturizer({}, pca_dim=cfg.get("pca_dim", 64), random_state=task["seed"]).fit(split.X_train)
    Z = f._space(split.X_train).astype(np.float64)
    ref = Z[rng.choice(len(Z), min(N_REF, len(Z)), replace=False)]
    X = Z[rng.choice(len(Z), N_POINTS, replace=False)]
    Dall = _dist(X, ref)                                       # n x N_REF distances to every centre in Q's support
    mu = Dall.mean(1, keepdims=True)
    S = np.maximum(mu - Dall, 0.0)
    KQ = S @ S.T / ref.shape[0]
    nq = float(np.linalg.norm(KQ))
    rows = []
    for k in KS:
        G_sum = np.zeros_like(KQ)
        G_sq = np.zeros_like(KQ)
        for _ in range(DRAWS):
            idx = rng.integers(0, len(ref), k)                 # i.i.d. centres from Q
            T = triangle(Dall[:, idx])
            G = T @ T.T / k
            G_sum += G
            G_sq += G * G
        Kbar = G_sum / DRAWS
        var = np.maximum(G_sq / DRAWS - Kbar * Kbar, 0.0) * DRAWS / (DRAWS - 1)
        raw = float(np.sum((Kbar - KQ) ** 2))
        noise = float(var.sum() / DRAWS)
        rows.append({"dataset": ds.name, "seed": task["seed"], "k": k, "bias_rel": float(np.sqrt(max(raw - noise, 0.0))) / nq,
                     "raw_rel": float(np.sqrt(raw)) / nq, "noise_rel": float(np.sqrt(noise)) / nq,
                     "draw_sd_rel": float(np.sqrt(var.sum())) / nq})
    return rows
