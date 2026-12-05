"""E8 - small 2-D computations behind two explanatory figures and the microsite's 3-D scenes.

kernel  The random-partition kernel k_Pi(x0, x) / M around fixed anchor points, on a grid, for
        random Voronoi banks of growing size M, re-seeded k-means banks and the heterogeneous bank,
        with an RBF kernel for reference; plus k-means label maps for the site's live kernel scene.
probe   The same linear read-out ("linear probe") on two representations of two concentric rings:
        the raw inputs and the stacked cluster code. Scores on the data and on a grid; accuracy on a
        held-out 30%.
helix   Two interleaved noisy helices in 3-D, clustered by five families: read-outs on the raw inputs,
        on each single clustering and on the stack, with held-out accuracy.

Writes ``results/arrays/illus_<scene>.npz``; ``cbc report`` turns them into figures and site data.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.datasets import make_circles, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ..encoders import KMeansEncoder, RandomVoronoiEncoder
from ..heads import linear_head
from ..stack import ClusterStackFeaturizer
from .toy import TOY_BANK

GRID = 64
K = 16
MS = [1, 4, 16, 64, 256]


def tasks(cfg):
    return [{"scene": "kernel"}, {"scene": "probe"}, {"scene": "helix"}]


def _helix(out):
    rng = np.random.default_rng(7)
    n = 2400
    t = rng.uniform(0, 4 * np.pi, n)
    y = rng.integers(0, 2, n)
    r = 1.0 + 0.25 * np.sin(3 * t)
    X = np.c_[r * np.cos(t + np.pi * y), r * np.sin(t + np.pi * y), (t - 2 * np.pi) / 3.0]
    X = (X + rng.normal(0, 0.12, X.shape)).astype(np.float32)
    tr, te = train_test_split(np.arange(n), test_size=0.3, random_state=0, stratify=y)
    bank = {"kmeans": {"ks": [12, 48], "encoding": "both"}, "gmm": {"ks": [12]}, "ward": {"ks": [24]},
            "spectral": {"ks": [16]}, "hdbscan": {"min_cluster_sizes": [20]}}
    f = ClusterStackFeaturizer(bank, pca_dim=None, random_state=0).fit(X[tr])
    F = sp.csr_matrix(f.transform(X))

    def fit(A):
        m = linear_head("classification", "l2", 10.0).fit(A[tr], y[tr])
        return m.predict_proba(A)[:, 1], float(m.score(A[te], y[te]))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p_scf, acc_scf = fit(F)
        p_lin, acc_lin = fit(X)
        layers, accs, tags = [], [], []
        for g in f.groups_:
            if g["family"] in ("kmeans", "gmm", "ward", "spectral", "hdbscan") and g["tag"] not in tags:
                B = F[:, g["start"]:g["stop"]]
                layers.append(np.asarray(B.argmax(axis=1)).ravel())
                accs.append(fit(B)[1])
                tags.append(g["tag"])
    np.savez_compressed(out / "illus_helix.npz", X=X, y=y, test=np.isin(np.arange(n), te), p_scf=p_scf,
                        p_linear=p_lin, acc_scf=acc_scf, acc_linear=acc_lin, tags=np.array(tags),
                        layers=np.stack(layers).astype(np.int16), layer_acc=np.array(accs))
    return [{"scene": "helix", "acc_scf": acc_scf, "acc_linear": acc_lin}]


def _grid(X, n=GRID, pad=0.35):
    lo, hi = X.min(0) - pad, X.max(0) + pad
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n))
    return gx, gy, np.c_[gx.ravel(), gy.ravel()].astype(np.float32)


def _labels(enc, Z):
    return np.stack([np.asarray(sp.csr_matrix(b.matrix).argmax(axis=1)).ravel() for b in enc.transform(Z)])


def _kernel_rows(L_grid, L_anchor):
    """k(x0, x)/M for every anchor: share of partitions in which grid point x shares x0's cell."""
    return np.stack([(L_grid == L_anchor[:, a:a + 1]).mean(0) for a in range(L_anchor.shape[1])])


def run(task, cfg):
    out = Path(cfg.get("results_dir", "results")) / "arrays"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    if task["scene"] == "helix":
        return _helix(out)
    if task["scene"] == "kernel":
        X, y = make_moons(1500, noise=0.12, random_state=0)
        X = StandardScaler().fit_transform(X).astype(np.float32)
        gx, gy, G = _grid(X)
        anchors = np.array([[-0.9, 0.9], [0.95, -0.9], [0.05, 0.05]], dtype=np.float32)
        res = {}
        rv = RandomVoronoiEncoder([K], n_draws=max(MS)).fit(X, rng)
        Lg, La = _labels(rv, G), _labels(rv, anchors)
        for M in MS:
            res[f"rv_M{M}"] = _kernel_rows(Lg[:M], La[:M])
        km = KMeansEncoder([K], seeds=list(range(64))).fit(X, rng)
        Kg, Ka = _labels(km, G), _labels(km, anchors)
        res["km_M64"] = _kernel_rows(Kg, Ka)
        f = ClusterStackFeaturizer(TOY_BANK, pca_dim=None, random_state=0).fit(X)
        hard = [b for b in f.transform_blocks(G) if b.family not in ("gmm", "kmeans-tri")]
        hard_a = [b for b in f.transform_blocks(anchors) if b.family not in ("gmm", "kmeans-tri")]
        Hg = np.stack([np.asarray(sp.csr_matrix(b.matrix).argmax(1)).ravel() for b in hard])
        Ha = np.stack([np.asarray(sp.csr_matrix(b.matrix).argmax(1)).ravel() for b in hard_a])
        res["scf_hard"] = _kernel_rows(Hg, Ha)
        d2 = ((G[None, :, :] - anchors[:, None, :]) ** 2).sum(-1)
        res["rbf"] = np.exp(-d2 / (2 * 0.35 ** 2))
        np.savez_compressed(out / "illus_kernel.npz", gx=gx, gy=gy, X=X, y=y, anchors=anchors, k=K, Ms=np.array(MS),
                            km_grid_labels=Kg.astype(np.int16), km_centres=np.stack([m.cluster_centers_ for _, _, m, _ in km.models]),
                            **{f"K_{k}": v.astype(np.float32) for k, v in res.items()})
        return [{"scene": "kernel"}]
    X, y = make_circles(1200, noise=0.08, factor=0.5, random_state=0)
    X = StandardScaler().fit_transform(X).astype(np.float32)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=0, stratify=y)
    gx, gy, G = _grid(X, n=48)
    f = ClusterStackFeaturizer(TOY_BANK, pca_dim=None, random_state=0).fit(X[tr])
    F, FG = sp.csr_matrix(f.transform(X)), f.transform(G)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = linear_head("classification", "l2", 1.0).fit(X[tr], y[tr])
        code = linear_head("classification", "l2", 1.0).fit(F[tr], y[tr])
    acc = {"acc_raw": raw.score(X[te], y[te]), "acc_code": code.score(F[te], y[te]),
           "acc_raw_train": raw.score(X[tr], y[tr]), "acc_code_train": code.score(F[tr], y[tr])}
    np.savez_compressed(
        out / "illus_probe.npz", gx=gx, gy=gy, X=X, y=y, test=np.isin(np.arange(len(y)), te),
        raw_pts=raw.decision_function(X), raw_grid=raw.decision_function(G),
        code_pts=code.decision_function(F), code_grid=code.decision_function(FG),
        n_cols=F.shape[1], n_blocks=len(f.groups_), n_train=len(tr), **acc,
    )
    return [{"scene": "probe", **{k: float(v) for k, v in acc.items()}}]
