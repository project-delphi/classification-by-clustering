"""E8 - small 2-D computations behind two explanatory figures and the microsite's 3-D scenes.

kernel  The random-partition kernel k_Pi(x0, x) / M around fixed anchor points, on a grid, for
        random Voronoi banks of growing size M, re-seeded k-means banks and the heterogeneous bank,
        with an RBF kernel for reference; plus k-means label maps for the site's live kernel scene.
probe   The same linear read-out ("linear probe") on two representations of two concentric rings:
        the raw inputs and the stacked cluster code. Scores on the data and on a grid; accuracy on a
        held-out 30%.
        Also a single 8-cell k-means read-out, and each point's score split into one term per clustering.
helix   Two interleaved noisy helices in 3-D, four cells per family: which families' cells follow the coils
        (graph, density) and which cut across them (centroid, hierarchical); plus one fine k-means.
kernel_check  Ridge on the hard cluster code against kernel ridge with the shared-cell count: same predictions.
triangle  One k-means on a line: each centre's one-hot and triangle score along the line, and ridge read-outs
        of a sine wave from the one-hot code (a staircase) and from the triangle code (a bent line).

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
from ..heads import coef_attribution, linear_head
from ..stack import ClusterStackFeaturizer
from .toy import TOY_BANK

GRID = 64
K = 16
PROBE_ONE = "kmeans:k=8:s=0"
MS = [1, 4, 16, 64, 256]


def tasks(cfg):
    return [{"scene": "kernel"}, {"scene": "probe"}, {"scene": "helix"}, {"scene": "kernel_check"}, {"scene": "triangle"}]


HELIX_BANK = {"kmeans": {"ks": [4, 48]}, "gmm": {"ks": [4]}, "ward": {"ks": [4]}, "birch": {"ks": [4]},
              "spectral": {"ks": [4]}, "hdbscan": {"min_cluster_sizes": [10]}}


def _helix(out):
    """Coarse clusterings of two coils: which families' cells follow the shape, and which cut across it.

    Every family gets four cells (HDBSCAN picks its own number), so the comparison is about cell *shape*,
    not count; one fine k-means (48 cells) shows that a centroid method can catch up by using many cells.
    """
    rng = np.random.default_rng(7)
    n = 2400
    t = rng.uniform(0, 4 * np.pi, n)
    y = rng.integers(0, 2, n)
    r = 1.0 + 0.25 * np.sin(3 * t)
    X = np.c_[r * np.cos(t + np.pi * y), r * np.sin(t + np.pi * y), (t - 2 * np.pi) / 3.0]
    X = (X + rng.normal(0, 0.12, X.shape)).astype(np.float32)
    tr, te = train_test_split(np.arange(n), test_size=0.3, random_state=0, stratify=y)
    f = ClusterStackFeaturizer(HELIX_BANK, pca_dim=None, random_state=0).fit(X[tr])
    F = sp.csr_matrix(f.transform(X))

    def fit(A):
        m = linear_head("classification", "l2", 10.0).fit(A[tr], y[tr])
        return m, m.predict_proba(A)[:, 1], float(m.score(A[te], y[te]))

    def purity(lab):  # share of points whose cell's majority class is their own class
        return float(sum(max((y[lab == c] == 1).sum(), (y[lab == c] == 0).sum()) for c in np.unique(lab)) / len(y))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coarse = [g for g in f.groups_ if g["k"] <= 8 or g["family"] == "hdbscan"]
        Fc = sp.hstack([F[:, g["start"]:g["stop"]] for g in coarse], format="csr")
        gc, w = [], 0
        for g in coarse:
            gc.append({**g, "start": w, "stop": w + g["stop"] - g["start"]})
            w = gc[-1]["stop"]
        m_scf, p_scf, acc_scf = fit(Fc)
        attrib = coef_attribution(m_scf, gc)
        _, p_lin, acc_lin = fit(X)
        layers, accs, tags, pur, cells = [], [], [], [], []
        for g in f.groups_:
            B = F[:, g["start"]:g["stop"]]
            lab = np.asarray(B.argmax(axis=1)).ravel()
            layers.append(lab)
            accs.append(fit(B)[2])
            tags.append(g["tag"])
            pur.append(purity(lab))
            cells.append(len(np.unique(lab)))
    np.savez_compressed(out / "illus_helix.npz", X=X, y=y, test=np.isin(np.arange(n), te), p_scf=p_scf,
                        p_linear=p_lin, acc_scf=acc_scf, acc_linear=acc_lin, tags=np.array(tags),
                        layers=np.stack(layers).astype(np.int16), layer_acc=np.array(accs),
                        layer_purity=np.array(pur), layer_cells=np.array(cells),
                        stack_tags=np.array([a["tag"] for a in attrib]), stack_mass=np.array([a["mass"] for a in attrib]))
    return [{"scene": "helix", "acc_scf": acc_scf, "acc_linear": acc_lin}]


def _kernel_check(out):
    """Numerical check of the kernel identity: ridge on the hard cluster code = kernel ridge with
    k(x, x') = number of clusterings in which x and x' share a cell."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import Ridge

    X, y = make_circles(1200, noise=0.08, factor=0.5, random_state=0)
    X = StandardScaler().fit_transform(X).astype(np.float32)
    t = 2.0 * y - 1.0
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=0, stratify=y)
    f = ClusterStackFeaturizer(TOY_BANK, pca_dim=None, random_state=0).fit(X[tr])
    hard = [b for b in f.transform_blocks(X) if b.family not in ("gmm", "kmeans-tri")]
    Phi = sp.hstack([sp.csr_matrix(b.matrix) for b in hard], format="csr").astype(np.float64).toarray()
    lam = 3.0
    ridge = Ridge(alpha=lam, fit_intercept=False, solver="cholesky").fit(Phi[tr], t[tr])  # exact solves, no iteration
    K = Phi @ Phi[tr].T  # K[i, j] = clusterings in which point i and training point j share a cell
    kr = KernelRidge(alpha=lam, kernel="precomputed").fit(K[tr], t[tr])
    a, b = ridge.predict(Phi[te]), kr.predict(K[te])
    labels = np.stack([np.asarray(sp.csr_matrix(b_.matrix).argmax(axis=1)).ravel() for b_ in hard])
    shared = (labels[:, te[:5], None] == labels[:, None, tr[:5]]).sum(0)  # direct count, 5 x 5 example
    np.savez_compressed(out / "illus_kernel_check.npz", max_abs_diff=float(np.abs(a - b).max()),
                        pred_scale=float(np.abs(a).max()), n_partitions=len(hard), n_cols=int(Phi.shape[1]),
                        K_example=K[te[:5], :5], shared_example=shared,
                        acc=float(((a > 0) == (t[te] > 0)).mean()), n_train=len(tr), n_test=len(te))
    return [{"scene": "kernel_check", "max_abs_diff": float(np.abs(a - b).max())}]


TRI_K = 6


def _triangle_line(out):
    """One- and triangle codes of a single k-means on [0, 1], and what a linear read-out can build from each.

    The same k columns, the same ridge: the one-hot read-out is one constant per cell, the triangle read-out
    a sum of tents, so it can slope inside a cell. R^2 is measured on a fine grid against the noise-free target.
    """
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 600).astype(np.float32)[:, None]
    g = np.linspace(0, 1, 801, dtype=np.float32)[:, None]
    target = lambda z: np.sin(2 * np.pi * z[:, 0])  # noqa: E731
    y = target(x) + rng.normal(0, 0.1, len(x))
    enc = KMeansEncoder([TRI_K], encoding="both").fit(x, np.random.default_rng(1))
    dense = lambda b: np.asarray(sp.csr_matrix(b.matrix).todense())  # noqa: E731
    (h_tr, t_tr), (h_g, t_g) = [[dense(b) for b in enc.transform(z)] for z in (x, g)]
    order = np.argsort(enc.models[0][2].cluster_centers_.ravel())  # left to right along the line
    res = {}
    for name, A, B in (("hard", h_tr, h_g), ("tri", t_tr, t_g)):
        p = Ridge(alpha=1e-3).fit(A, y).predict(B)
        t = target(g)
        res[f"pred_{name}"] = p
        res[f"r2_{name}"] = float(1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum())
    np.savez_compressed(out / "illus_triangle.npz", grid=g[:, 0], x=x[:, 0], y=y, target=target(g), k=TRI_K,
                        centres=enc.models[0][2].cluster_centers_.ravel()[order],
                        hard=h_g[:, order], tri=t_g[:, order], zero_frac=float((t_tr == 0).mean()), **res)
    return [{"scene": "triangle", "r2_hard": res["r2_hard"], "r2_tri": res["r2_tri"]}]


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
    if task["scene"] == "kernel_check":
        return _kernel_check(out)
    if task["scene"] == "triangle":
        return _triangle_line(out)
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
    one = next(g for g in f.groups_ if g["tag"] == PROBE_ONE)  # a single coarse clustering, for contrast
    F1, FG1 = F[:, one["start"]:one["stop"]], sp.csr_matrix(FG)[:, one["start"]:one["stop"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = linear_head("classification", "l2", 1.0).fit(X[tr], y[tr])
        code = linear_head("classification", "l2", 1.0).fit(F[tr], y[tr])
        single = linear_head("classification", "l2", 1.0).fit(F1[tr], y[tr])
    acc = {"acc_raw": raw.score(X[te], y[te]), "acc_code": code.score(F[te], y[te]),
           "acc_raw_train": raw.score(X[tr], y[tr]), "acc_code_train": code.score(F[tr], y[tr]),
           "acc_one": single.score(F1[te], y[te])}
    # each point's score split into one term per clustering: sum over the block's columns of weight x code
    w = code.coef_.ravel()
    contrib = np.stack([np.asarray(F[:, g["start"]:g["stop"]] @ w[g["start"]:g["stop"]]).ravel() for g in f.groups_], 1)
    cell = np.stack([np.asarray(F[:, g["start"]:g["stop"]].argmax(axis=1)).ravel() for g in f.groups_], 1)
    LG = np.stack([np.asarray(sp.csr_matrix(FG)[:, g["start"]:g["stop"]].argmax(axis=1)).ravel() for g in f.groups_])
    np.savez_compressed(
        out / "illus_probe.npz", gx=gx, gy=gy, X=X, y=y, test=np.isin(np.arange(len(y)), te),
        raw_pts=raw.decision_function(X), raw_grid=raw.decision_function(G),
        code_pts=code.decision_function(F), code_grid=code.decision_function(FG),
        one_pts=single.decision_function(F1), one_grid=single.decision_function(FG1), one_tag=PROBE_ONE,
        contrib=contrib.astype(np.float32), cell=cell.astype(np.int16), intercept=float(code.intercept_[0]),
        tags=np.array([g["tag"] for g in f.groups_]), soft=np.array([g["family"] in ("gmm", "kmeans-tri") for g in f.groups_]),
        grid_labels=LG.astype(np.int16),
        n_cols=F.shape[1], n_blocks=len(f.groups_), n_train=len(tr), **acc,
    )
    return [{"scene": "probe", **{k: float(v) for k, v in acc.items()}}]
