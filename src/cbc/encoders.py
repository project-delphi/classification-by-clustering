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


def triangle(dist: np.ndarray) -> np.ndarray:
    """Coates et al. (2011) 'triangle' activation: max(0, mean(z) - z_j)."""
    return np.maximum(0.0, dist.mean(axis=1, keepdims=True) - dist).astype(np.float32)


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


FAMILIES = {
    "kmeans": KMeansEncoder,
    "bisecting": BisectingEncoder,
    "gmm": GMMEncoder,
    "ward": WardEncoder,
    "spectral": SpectralEncoder,
    "hdbscan": HDBSCANEncoder,
    "birch": BirchEncoder,
    "rp-kmeans": SubspaceKMeansEncoder,
}
