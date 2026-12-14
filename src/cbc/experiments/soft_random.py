"""E12 (v4) - why do triangle codes around *random* centres match or beat triangle codes around learned ones?

All variants are triangle codes in the SCF clustering space (PCA to 64 dims when wider), read out by the
same L2 model with the shared selection protocol. A "draw" is one set of centres at each k in KS.

  learned@M      k-means centres, M restarts per k                      (learned, nearly deterministic)
  random@M       M independent draws of k random training points per k  (random, independent)
  bagged@4       k-means on a random half of the data, 4 draws          (learned, but diverse)
  kpp@4          k-means++ seeding without Lloyd steps, 4 draws         (spread-out random)
  rbf@4          the random@4 centres with a Gaussian activation        (same centres, other kernel)
  random-k=K     one k only, as many draws as keep ~2,720 centres       (does k matter, or only the total?)
  learned-k=K    the same split for k-means

Diagnostics on a fixed training subsample (theory of Section 4): the centred alignment between the kernels of two
draws, how many principal directions the stacked code spans as draws are added (99%-variance rank and entropy
rank), the novelty of each new draw (the share of its code the earlier draws cannot reproduce linearly), and the
centred kernel-target alignment.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import kmeans_plusplus

from .. import data
from ..encoders import KMeansEncoder, triangle
from ..stack import ClusterStackFeaturizer, cap_bank
from .common import fit_eval_l2

KS = [8, 32, 128, 512]
MS = [1, 2, 4, 8]
TOTAL = 2720  # centres in the default random triangle bank: 4 draws x (8 + 32 + 128 + 512)
SPLIT_KS = [8, 32, 128, 512]
MAX_TRAIN = 20_000  # training rows used by this analysis (stratified subsample on larger sets)
FULL_LLOYD = 10**12  # learned arms always use full Lloyd k-means (never mini-batch), so they are not handicapped
N_DIAG = 2000


def tasks(cfg):
    c = cfg["soft_random"]
    return [{"dataset": d, "seed": s} for d in c["datasets"] for s in c["seeds"]]


def _dist(X, C):
    return np.sqrt(np.maximum(0.0, (X * X).sum(1)[:, None] - 2.0 * X @ C.T + (C * C).sum(1)[None, :]))


def _tri_code(C, Ztr, Zte):
    """Triangle code around centres C, scaled by its training maximum (as the encoders do)."""
    a, b = triangle(_dist(Ztr, C)), triangle(_dist(Zte, C))
    s = float(a.max()) or 1.0
    return a / s, b / s


def _rbf_code(mult):
    """Gaussian code around centres C; squared bandwidth = mult x the median squared distance to the centres."""
    def code(C, Ztr, Zte):
        Dtr, Dte = _dist(Ztr, C) ** 2, _dist(Zte, C) ** 2
        s2 = mult * (float(np.median(Dtr)) or 1.0)
        return np.exp(-Dtr / (2 * s2)).astype(np.float32), np.exp(-Dte / (2 * s2)).astype(np.float32)
    return code


RBF_MULTS = [1 / 64, 1 / 16, 1 / 4]
RBF_MULTS_WIDE = [1 / 64, 1 / 16, 1 / 4, 1.0, 4.0, 16.0]  # v6: reaches widths well above the median distance


def _draws(centre_sets, code, Ztr, Zte):
    """centre_sets: list (one per draw) of lists of centre arrays (one per k) -> per-draw (train, test) codes."""
    out = []
    for cs in centre_sets:
        parts = [code(C, Ztr, Zte) for C in cs]
        out.append((np.hstack([p[0] for p in parts]), np.hstack([p[1] for p in parts])))
    return out


def _stack(draws, m):
    return np.hstack([d[0] for d in draws[:m]]), np.hstack([d[1] for d in draws[:m]])


def _centred_gram(F):
    F = F - F.mean(0, keepdims=True)
    return F @ F.T


def _align(A, B):
    return float((A * B).sum() / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-12))


def _spectrum(F):
    lam = np.clip(np.linalg.eigvalsh(_centred_gram(F)), 0, None)[::-1]
    return lam / (lam.sum() + 1e-12)


def _rank99(F):
    """Number of principal directions holding 99% of the centred code's variance."""
    return int(np.searchsorted(np.cumsum(_spectrum(F)), 0.99) + 1)


def _entropy_rank(F):
    """exp(entropy) of the normalised spectrum (Roy and Vetterli's effective rank)."""
    p = _spectrum(F)
    p = p[p > 1e-15]
    return float(np.exp(-(p * np.log(p)).sum()))


def _novelty(prev, new):
    """Share of the new draw's centred code that the previous draws' codes cannot reproduce linearly."""
    A, B = prev - prev.mean(0), new - new.mean(0)
    coef, *_ = np.linalg.lstsq(A, B, rcond=None)
    return float(((B - A @ coef) ** 2).sum() / ((B ** 2).sum() + 1e-12))


def _target_gram(y, task):
    Y = np.eye(int(y.max()) + 1)[y.astype(int)] if task == "classification" else y[:, None].astype(float)
    Y = Y - Y.mean(0, keepdims=True)
    return Y @ Y.T


def run(task, cfg):
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    split = data.split_dataset(ds, task["seed"])
    seed = task["seed"]
    rng = np.random.default_rng(seed + 202)
    clf = split.task == "classification"
    if len(split.y_train) > MAX_TRAIN:  # same subsample for every variant
        from ..methods import _cap

        idx = _cap(split.y_train, MAX_TRAIN, seed, clf)
        split = data.Split(**{**split.__dict__, "X_train": split.X_train[idx], "y_train": split.y_train[idx]})
    f = ClusterStackFeaturizer({}, pca_dim=cfg.get("pca_dim", 64), random_state=seed).fit(split.X_train)
    Ztr, Zte = f._space(split.X_train), f._space(split.X_test)
    n = len(Ztr)
    ks = cap_bank({"kmeans": {"ks": KS}}, n)["kmeans"]["ks"]
    M = max(MS)

    def rand_set(k):
        return Ztr[rng.choice(n, min(k, n), replace=False)]

    # centre sets, one entry per draw
    random_sets = [[rand_set(k) for k in ks] for _ in range(M)]
    km = KMeansEncoder(ks, seeds=list(range(M)), encoding="triangle", minibatch_above=FULL_LLOYD).fit(Ztr, rng)
    learned_sets = [[mdl.cluster_centers_.astype(np.float32) for k, s, mdl, _ in km.models if s == r] for r in range(M)]
    bagged_sets = []
    for _ in range(4):
        half = rng.choice(n, n // 2, replace=False)
        e = KMeansEncoder(ks, seeds=[0], encoding="triangle", minibatch_above=FULL_LLOYD).fit(Ztr[half], rng)
        bagged_sets.append([mdl.cluster_centers_.astype(np.float32) for _, _, mdl, _ in e.models])
    kpp_sets = [[kmeans_plusplus(Ztr, k, random_state=int(rng.integers(2**31 - 1)))[0].astype(np.float32)
                 for k in ks] for _ in range(4)]

    rand_d = _draws(random_sets, _tri_code, Ztr, Zte)
    learn_d = _draws(learned_sets, _tri_code, Ztr, Zte)
    rows = []
    wide = bool(cfg.get("soft_random", {}).get("wide", False))

    def ev(name, A, B, **extra):
        r = fit_eval_l2(A, split.y_train, B, split, seed, wide=wide)
        rows.append({**r, "variant": name, **extra})

    for m in MS:
        ev(f"learned@{m}", *_stack(learn_d, m), family="learned", draws=m)
        ev(f"random@{m}", *_stack(rand_d, m), family="random", draws=m)
    ev("bagged@4", *_stack(_draws(bagged_sets, _tri_code, Ztr, Zte), 4), family="bagged", draws=4)
    ev("kpp@4", *_stack(_draws(kpp_sets, _tri_code, Ztr, Zte), 4), family="kpp", draws=4)
    # Gaussian activation on the same centres; bandwidth chosen on the inner validation split (test-clean)
    best = None
    for mult in (RBF_MULTS_WIDE if wide else RBF_MULTS):
        A, B = _stack(_draws(random_sets[:4], _rbf_code(mult), Ztr, Zte), 4)
        r = fit_eval_l2(A, split.y_train, B, split, seed, wide=wide)
        if best is None or r["val_score"] > best[0]["val_score"]:
            best = (r, mult)
    rows.append({**best[0], "variant": "rbf@4", "family": "rbf", "draws": 4, "rbf_mult": best[1]})

    # does k matter for random centres, or only the total number of centres?
    for k in SPLIT_KS:
        if k > max(ks):
            continue
        r_draws = max(1, round(TOTAL / k))
        sets = [[rand_set(k)] for _ in range(r_draws)]
        ev(f"random-k={k}", *_stack(_draws(sets, _tri_code, Ztr, Zte), r_draws), family="random-split", k=k,
           draws=r_draws)
    for k in (32, max(ks)):
        r_draws = max(1, round(TOTAL / k))
        e = KMeansEncoder([k], seeds=list(range(r_draws)), encoding="triangle", minibatch_above=FULL_LLOYD).fit(Ztr, rng)
        sets = [[mdl.cluster_centers_.astype(np.float32)] for _, _, mdl, _ in e.models]
        ev(f"learned-k={k}", *_stack(_draws(sets, _tri_code, Ztr, Zte), r_draws), family="learned-split", k=k,
           draws=r_draws)

    # diagnostics on a fixed subsample of training points
    sub = rng.choice(n, min(N_DIAG, n), replace=False)
    Ky = _target_gram(split.y_train[sub], split.task)
    diag = {}
    for fam, draws in (("random", rand_d), ("learned", learn_d)):
        grams = [_centred_gram(d[0][sub]) for d in draws]
        pairs = [_align(grams[i], grams[j]) for i in range(M) for j in range(i + 1, M)]
        codes = [d[0][sub] for d in draws]
        diag[fam] = {
            "rho": float(np.mean(pairs)),
            "rank99": {m: _rank99(np.hstack(codes[:m])) for m in MS},
            "entropy_rank": {m: _entropy_rank(np.hstack(codes[:m])) for m in MS},
            # pairwise, so each regression has far fewer columns than points
            "novelty": float(np.mean([_novelty(codes[i], codes[j]) for i in range(4) for j in range(4) if i != j])),
            "target_alignment": {m: _align(sum(grams[:m]), Ky) for m in MS},
        }
    for r in rows:
        r.update(dataset=ds.name, task=ds.task, seed=seed, n_train=n, diagnostics=None)
    rows.append({"variant": "_diagnostics", "dataset": ds.name, "task": ds.task, "seed": seed, "n_train": n,
                 "diagnostics": diag})
    return rows
