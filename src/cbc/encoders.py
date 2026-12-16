"""Clustering encoders: unsupervised maps  x -> sparse/dense membership codes.

Each encoder is fit on (unlabelled) training inputs and exposes
``transform(X) -> list[Block]`` where every :class:`Block` is one partition (or
soft partition) of input space at one granularity.  Algorithms that are not
natively inductive (Ward, spectral, HDBSCAN) are fit on a subsample and
extended out-of-sample with a k-nearest-neighbour vote over the subsample's
labels, which preserves non-convex cluster shapes (unlike nearest-centroid).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster, ward
from sklearn.cluster import (
    HDBSCAN,
    Birch,
    BisectingKMeans,
    KMeans,
    MiniBatchKMeans,
    SpectralClustering,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors


@dataclass
class Block:
    family: str
    k: int  # nominal granularity (number of cells / components)
    tag: str  # unique identifier, e.g. "kmeans:k=64:s=0"
    matrix: sp.csr_matrix | np.ndarray


def onehot(labels: np.ndarray, n_cols: int | None = None) -> sp.csr_matrix:
    labels = np.asarray(labels)
    n = len(labels)
    n_cols = int(labels.max()) + 1 if n_cols is None else n_cols
    return sp.csr_matrix(
        (np.ones(n, dtype=np.float32), (np.arange(n), labels)), shape=(n, n_cols)
    )


def gated_block(labels: np.ndarray, k: int, Z: np.ndarray):
    """Row-wise Kronecker  onehot(c(x)) (x) z : a separate linear model per cell."""
    n, d = Z.shape
    rows = np.repeat(np.arange(n), d)
    cols = (labels[:, None] * d + np.arange(d)[None, :]).ravel()
    return sp.csr_matrix((Z.ravel() / 3.0, (rows, cols)), shape=(n, k * d), dtype=np.float32)


def triangle(dist: np.ndarray, threshold: str = "mean") -> np.ndarray:
    """Coates et al. (2011) 'triangle' activation: max(0, mean(z) - z_j).

    ``threshold="median"`` (a post hoc variant, used only by the ``tri_threshold`` study) replaces the mean distance by
    the median one, which switches on exactly half the centres for every point and is not pulled up by a few far
    centres, as the mean is.
    """
    if threshold == "mean":
        thr = dist.mean(axis=1, keepdims=True)
    elif threshold == "median":
        thr = np.median(dist, axis=1, keepdims=True)
    else:
        raise ValueError(f"unknown triangle threshold {threshold!r}")
    return np.maximum(0.0, thr - dist).astype(np.float32)


def _sub(X, m, rng):
    if len(X) <= m:
        return X
    return X[rng.choice(len(X), m, replace=False)]


class _KNNExtender:
    """Out-of-sample extension of a transductive clustering by kNN vote."""

    def __init__(self, Xs, labels, n_neighbors=5):
        uniq, lab = np.unique(labels, return_inverse=True)
        self.n_cols = len(uniq)
        self.clf = KNeighborsClassifier(n_neighbors=min(n_neighbors, len(Xs))).fit(Xs, lab)

    def __call__(self, X):
        return onehot(self.clf.predict(X), self.n_cols)


# --------------------------------------------------------------------------- #


class Encoder:
    family = "base"

    def fit(self, X, rng):  # pragma: no cover - interface
        raise NotImplementedError

    def transform(self, X) -> list[Block]:  # pragma: no cover - interface
        raise NotImplementedError


class KMeansEncoder(Encoder):
    """Lloyd/k-means++ (or mini-batch for large n) at several k."""

    family = "kmeans"

    def __init__(self, ks, seeds=(0,), encoding="onehot", minibatch_above=20_000):
        self.ks, self.seeds, self.encoding = list(ks), list(seeds), encoding
        self.minibatch_above = minibatch_above

    def fit(self, X, rng):
        self.models = []
        for k in self.ks:
            for s in self.seeds:
                rs = int(rng.integers(2**31 - 1)) + s
                if len(X) > self.minibatch_above:
                    m = MiniBatchKMeans(k, batch_size=4096, n_init=3, random_state=rs)
                else:
                    m = KMeans(k, n_init=1, random_state=rs)
                m.fit(X)
                # normalise triangle activations by their training-set maximum
                scale = float(triangle(m.transform(X[:5000])).max()) or 1.0
                self.models.append((k, s, m, scale))
        return self

    def transform(self, X):
        out = []
        for k, s, m, scale in self.models:
            if self.encoding in ("onehot", "both"):
                out.append(Block(self.family, k, f"{self.family}:k={k}:s={s}", onehot(m.predict(X), k)))
            if self.encoding in ("triangle", "both"):
                out.append(Block(self.family + "-tri", k, f"{self.family}-tri:k={k}:s={s}", triangle(m.transform(X)) / scale))
        return out


class BisectingEncoder(Encoder):
    """Divisive bisecting k-means; one fit per k (tree differs by k)."""

    family = "bisecting"

    def __init__(self, ks):
        self.ks = list(ks)

    def fit(self, X, rng):
        self.models = [
            (k, BisectingKMeans(k, random_state=int(rng.integers(2**31 - 1)), bisecting_strategy="largest_cluster").fit(X))
            for k in self.ks
        ]
        return self

    def transform(self, X):
        return [Block(self.family, k, f"{self.family}:k={k}", onehot(m.predict(X), k)) for k, m in self.models]


class GMMEncoder(Encoder):
    """Diagonal Gaussian mixture; emits soft posteriors (normalised RBF units)."""

    family = "gmm"

    def __init__(self, ks, max_fit=20_000, covariance_type="diag"):
        self.ks, self.max_fit, self.cov = list(ks), max_fit, covariance_type

    def fit(self, X, rng):
        Xs = _sub(X, self.max_fit, rng)
        self.models = [
            (k, GaussianMixture(k, covariance_type=self.cov, reg_covar=1e-3, max_iter=100,
                                random_state=int(rng.integers(2**31 - 1))).fit(Xs))
            for k in self.ks
        ]
        return self

    def transform(self, X):
        return [Block(self.family, k, f"{self.family}:k={k}", m.predict_proba(X).astype(np.float32)) for k, m in self.models]


class WardEncoder(Encoder):
    """Agglomerative Ward linkage on a subsample, cut at several k (nested)."""

    family = "ward"

    def __init__(self, ks, max_fit=4000):
        self.ks, self.max_fit = list(ks), max_fit

    def fit(self, X, rng):
        Xs = _sub(X, self.max_fit, rng)
        Z = ward(Xs)
        self.ext = []
        for k in self.ks:
            k_eff = min(k, len(Xs))
            lab = fcluster(Z, t=k_eff, criterion="maxclust") - 1
            self.ext.append((k, _KNNExtender(Xs, lab)))
        return self

    def transform(self, X):
        return [Block(self.family, k, f"{self.family}:k={k}", e(X)) for k, e in self.ext]


class SpectralEncoder(Encoder):
    """Normalised spectral clustering (kNN graph) on a subsample."""

    family = "spectral"

    def __init__(self, ks, max_fit=3000, n_neighbors=15):
        self.ks, self.max_fit, self.nn = list(ks), max_fit, n_neighbors

    def fit(self, X, rng):
        Xs = _sub(X, self.max_fit, rng)
        self.ext = []
        for k in self.ks:
            sc = SpectralClustering(
                n_clusters=min(k, len(Xs) - 1), affinity="nearest_neighbors",
                n_neighbors=min(self.nn, len(Xs) - 1), assign_labels="cluster_qr",
                random_state=int(rng.integers(2**31 - 1)),
            )
            self.ext.append((k, _KNNExtender(Xs, sc.fit_predict(Xs))))
        return self

    def transform(self, X):
        return [Block(self.family, k, f"{self.family}:k={k}", e(X)) for k, e in self.ext]


class HDBSCANEncoder(Encoder):
    """Density-based HDBSCAN; noise is kept as its own cell."""

    family = "hdbscan"

    def __init__(self, min_cluster_sizes, max_fit=5000):
        self.mcs, self.max_fit = list(min_cluster_sizes), max_fit

    def fit(self, X, rng):
        Xs = _sub(X, self.max_fit, rng)
        self.ext = []
        for m in self.mcs:
            lab = HDBSCAN(min_cluster_size=max(2, min(m, len(Xs) // 4)), copy=True).fit_predict(Xs)
            self.ext.append((m, len(np.unique(lab)), _KNNExtender(Xs, lab)))
        return self

    def transform(self, X):
        return [Block(self.family, nk, f"{self.family}:mcs={m}", e(X)) for m, nk, e in self.ext]


class BirchEncoder(Encoder):
    """BIRCH CF-tree with a global agglomerative step."""

    family = "birch"

    def __init__(self, ks, max_fit=10_000):
        self.ks, self.max_fit = list(ks), max_fit

    def fit(self, X, rng):
        Xs = _sub(X, self.max_fit, rng)
        probe = _sub(Xs, 1000, rng)
        d, _ = NearestNeighbors(n_neighbors=2).fit(probe).kneighbors(probe)
        thr = float(np.median(d[:, 1])) * 1.5 + 1e-6
        self.models = []
        for k in self.ks:
            m = Birch(threshold=thr, n_clusters=None).fit(Xs)
            n_sub = len(m.subcluster_centers_)
            if n_sub > k:
                m.set_params(n_clusters=k)
                m.partial_fit()  # global clustering step only
            self.models.append((k, m))
        return self

    def transform(self, X):
        out = []
        for k, m in self.models:
            lab = m.predict(X)
            out.append(Block(self.family, k, f"{self.family}:k={k}", onehot(lab, int(max(lab.max() + 1, k)))))
        return out


class SubspaceKMeansEncoder(Encoder):
    """k-means on random Gaussian projections (diversity via random subspaces)."""

    family = "rp-kmeans"

    def __init__(self, k=64, n_members=4, dim=6):
        self.k, self.n_members, self.dim = k, n_members, dim

    def fit(self, X, rng):
        d = X.shape[1]
        r = min(self.dim, d)
        self.members = []
        for i in range(self.n_members):
            P = rng.normal(size=(d, r)).astype(np.float32) / np.sqrt(r)
            Z = X @ P
            m = (MiniBatchKMeans if len(X) > 20_000 else KMeans)(
                self.k, n_init=1, random_state=int(rng.integers(2**31 - 1))
            ).fit(Z)
            self.members.append((i, P, m))
        return self

    def transform(self, X):
        return [
            Block(self.family, self.k, f"{self.family}:k={self.k}:m={i}", onehot(m.predict(X @ P), self.k))
            for i, P, m in self.members
        ]


# ----------------------------------------------------------------- axis-aware families (v3)
# Every family above clusters in one rotated (PCA) space, so all features enter every distance. On
# tabular data with a few informative features among many, that dilutes the cells, and tree ensembles,
# whose splits are axis-aligned, win. The two families below cluster *original features*: one at a time
# (additive structure, as in a GAM) and a few at a time (low-order interactions). ``space = "raw"`` tells
# the featurizer to hand them the standardised inputs rather than the PCA space.


def _graded_columns(X, max_fit=20_000, rng=None):
    """Columns with more than two distinct values: one-hot indicator columns are already a partition."""
    Xs = _sub(X, max_fit, rng) if rng is not None else X[:max_fit]
    return np.array([j for j in range(X.shape[1]) if len(np.unique(Xs[:, j])) > 2], dtype=int)


class MarginalEncoder(Encoder):
    """1-D k-means on every graded feature: k intervals per feature, one partition each.

    The read-out then fits a step function of each feature and adds them up, i.e. an additive model
    (GAM) learned without labels for the bin edges.
    """

    family = "marginal"
    space = "raw"

    def __init__(self, k=8, max_fit=20_000):
        self.k, self.max_fit = k, max_fit

    def fit(self, X, rng):
        Xs = _sub(X, self.max_fit, rng)
        self.cols = _graded_columns(Xs)
        self.edges = []
        for j in self.cols:
            v = np.sort(Xs[:, j])
            u = np.unique(v)
            k = min(self.k, len(u))
            if len(u) <= k:  # few levels: one cell per level
                c = u
            else:  # 1-D k-means, initialised at quantiles (exact Lloyd in 1-D is cheap)
                c = np.quantile(v, (np.arange(k) + 0.5) / k)
                for _ in range(30):
                    lab = np.searchsorted((c[1:] + c[:-1]) / 2, v)
                    new = np.array([v[lab == i].mean() if (lab == i).any() else c[i] for i in range(k)])
                    if np.allclose(new, c):
                        break
                    c = np.sort(new)
            self.edges.append(((c[1:] + c[:-1]) / 2).astype(np.float32))
        return self

    def transform(self, X):
        return [Block(self.family, len(e) + 1, f"{self.family}:k={self.k}:j={j}",
                      onehot(np.searchsorted(e, X[:, j]), len(e) + 1)) for j, e in zip(self.cols, self.edges)]


class AxisSubspaceEncoder(Encoder):
    """k-means on random subsets of ``dim`` original (graded) features: axis-aligned, low-order interactions.

    Unlike ``rp-kmeans`` (random *directions* that mix all features), each member sees only a few raw
    features, so its cells can resolve an interaction between them that full-space cells blur.
    """

    family = "subspace"
    space = "raw"

    def __init__(self, k=32, n_members=8, dim=3, minibatch_above=20_000):
        self.k, self.n_members, self.dim, self.minibatch_above = k, n_members, dim, minibatch_above

    def fit(self, X, rng):
        cols = _graded_columns(X, rng=rng)
        if len(cols) == 0:
            cols = np.arange(X.shape[1])
        self.members = []
        for i in range(self.n_members):
            S = np.sort(rng.choice(cols, min(self.dim, len(cols)), replace=False))
            rs = int(rng.integers(2**31 - 1))
            m = (MiniBatchKMeans(self.k, batch_size=4096, n_init=3, random_state=rs) if len(X) > self.minibatch_above
                 else KMeans(self.k, n_init=1, random_state=rs)).fit(X[:, S])
            self.members.append((i, S, m))
        return self

    def transform(self, X):
        return [Block(self.family, self.k, f"{self.family}:k={self.k}:m={i}", onehot(m.predict(X[:, S]), self.k))
                for i, S, m in self.members]


# ----------------------------------------------------------------- random partitions
# Not in DEFAULT_BANK: these are controls that ask whether *learning* a partition matters. Averaged
# over many draws, their co-association counts estimate a random-partition kernel (Davies & Ghahramani).


def _nearest(X, C, chunk=8192):
    out = np.empty(len(X), dtype=np.int64)
    cc = (C * C).sum(1)
    for i in range(0, len(X), chunk):
        B = X[i:i + chunk]
        out[i:i + chunk] = np.argmin(cc[None, :] - 2.0 * B @ C.T, axis=1)
    return out


class RandomVoronoiEncoder(Encoder):
    """Voronoi cells around k training points drawn at random: k-means with zero Lloyd iterations.

    ``encoding="triangle"`` also emits the triangle code around the random centres, which tests
    whether the strength of triangle k-means codes comes from learned centres or from the graded code alone.
    """

    family = "random-voronoi"

    def __init__(self, ks, n_draws=1, encoding="onehot"):
        self.ks, self.n_draws, self.encoding = list(ks), n_draws, encoding

    def fit(self, X, rng):
        self.centres = []
        for k in self.ks:
            for r in range(self.n_draws):
                C = X[rng.choice(len(X), min(k, len(X)), replace=False)].astype(np.float32)
                d = np.sqrt(np.maximum(0, (C * C).sum(1)[None, :] - 2 * X[:5000] @ C.T + (X[:5000] ** 2).sum(1)[:, None]))
                self.centres.append((k, r, C, float(triangle(d).max()) or 1.0))
        return self

    def transform(self, X):
        out = []
        for k, r, C, scale in self.centres:
            if self.encoding in ("onehot", "both"):
                out.append(Block(self.family, k, f"{self.family}:k={k}:r={r}", onehot(_nearest(X, C), len(C))))
            if self.encoding in ("triangle", "both"):
                d = np.sqrt(np.maximum(0, (C * C).sum(1)[None, :] - 2 * X @ C.T + (X * X).sum(1)[:, None]))
                out.append(Block(self.family + "-tri", k, f"{self.family}-tri:k={k}:r={r}", triangle(d) / scale))
        return out


class RandomTreesEncoder(Encoder):
    """Totally random trees (unsupervised extremely randomised trees): each tree's leaves are a partition."""

    family = "random-trees"

    def __init__(self, ks, n_draws=1):
        self.ks, self.n_draws = list(ks), n_draws

    def fit(self, X, rng):
        from sklearn.ensemble import RandomTreesEmbedding

        self.models = []
        for k in self.ks:
            m = RandomTreesEmbedding(n_estimators=self.n_draws, max_leaf_nodes=max(2, k), max_depth=None,
                                     random_state=int(rng.integers(2**31 - 1))).fit(X)
            leaves = m.apply(X)
            maps = [{v: j for j, v in enumerate(np.unique(leaves[:, t]))} for t in range(leaves.shape[1])]
            self.models.append((k, m, maps))
        return self

    def transform(self, X):
        out = []
        for k, m, maps in self.models:
            leaves = m.apply(X)
            for t, mp in enumerate(maps):
                lab = np.array([mp.get(v, 0) for v in leaves[:, t]])
                out.append(Block(self.family, k, f"{self.family}:k={k}:t={t}", onehot(lab, len(mp))))
        return out


FAMILIES = {
    "kmeans": KMeansEncoder,
    "bisecting": BisectingEncoder,
    "gmm": GMMEncoder,
    "ward": WardEncoder,
    "spectral": SpectralEncoder,
    "hdbscan": HDBSCANEncoder,
    "birch": BirchEncoder,
    "rp-kmeans": SubspaceKMeansEncoder,
    "marginal": MarginalEncoder,
    "subspace": AxisSubspaceEncoder,
    "random-voronoi": RandomVoronoiEncoder,
    "random-trees": RandomTreesEncoder,
}
