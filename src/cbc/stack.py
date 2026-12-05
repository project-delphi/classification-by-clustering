"""Stacked Cluster Features (SCF).

``ClusterStackFeaturizer`` fits a *bank* of heterogeneous clustering encoders
(k-means, bisecting k-means, GMM, Ward, spectral, HDBSCAN, BIRCH, random
subspace k-means) at several granularities on unlabelled inputs and
concatenates their membership codes into one sparse design matrix

    Phi(x) = [ phi_1(x) | phi_2(x) | ... | phi_M(x) ],

where each ``phi_m`` is a one-hot cell indicator (hard partitions) or a vector
of posterior responsibilities (soft partitions).  A sparse/ridge linear model is
then fit on ``Phi`` (see :mod:`cbc.heads`).  Column groups are tracked so that
learned coefficients can be attributed back to (family, k).
"""

from __future__ import annotations

import copy
import time

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA

from .encoders import FAMILIES, Block

# The default bank used throughout the paper ("SCF-full").
DEFAULT_BANK: dict[str, dict] = {
    "kmeans": {"ks": [8, 32, 128, 512], "seeds": [0], "encoding": "both"},
    "bisecting": {"ks": [16, 64, 256]},
    "gmm": {"ks": [8, 32]},
    "ward": {"ks": [16, 64, 256]},
    "spectral": {"ks": [16, 64]},
    "hdbscan": {"min_cluster_sizes": [10, 40]},
    "birch": {"ks": [32, 128]},
    "rp-kmeans": {"k": 64, "n_members": 4, "dim": 6},
}


def cap_bank(bank: dict, n_train: int, min_per_cell: int = 4) -> dict:
    """Drop granularities that would leave < ``min_per_cell`` points per cell."""
    kmax = max(2, n_train // min_per_cell)
    out = copy.deepcopy(bank)
    for fam, cfg in out.items():
        if "ks" in cfg:
            ks = [k for k in cfg["ks"] if k <= kmax]
            cfg["ks"] = ks or [min(cfg["ks"][0], kmax)]
        if fam == "rp-kmeans":
            cfg["k"] = min(cfg["k"], kmax)
    return out


class ClusterStackFeaturizer(TransformerMixin, BaseEstimator):
    """Unsupervised map x -> [phi_1(x); ...; phi_M(x)] (a scikit-learn transformer; ``y`` is ignored).

    ``bank=None`` uses :data:`DEFAULT_BANK`. After ``transform``, ``groups_`` lists the column block of
    every partition as ``{"family", "k", "tag", "start", "stop"}``.
    """

    def __init__(self, bank: dict | None = None, pca_dim: int | None = 64,
                 include_raw: bool = False, random_state: int = 0, verbose: bool = False):
        self.bank = bank
        self.pca_dim = pca_dim
        self.include_raw = include_raw
        self.random_state = random_state
        self.verbose = verbose

    # ------------------------------------------------------------------ fit
    def fit(self, X: np.ndarray, y=None):
        X = np.asarray(X, dtype=np.float32)
        self.n_features_in_ = X.shape[1]
        rng = np.random.default_rng(self.random_state)
        self.pca_ = None
        if self.pca_dim is not None and X.shape[1] > self.pca_dim:
            self.pca_ = PCA(self.pca_dim, random_state=self.random_state).fit(X)
        Z = self._space(X)
        bank = cap_bank(DEFAULT_BANK if self.bank is None else self.bank, len(X))
        self.encoders_, self.fit_seconds_ = [], {}
        for fam, cfg in bank.items():
            t = time.perf_counter()
            enc = FAMILIES[fam](**cfg).fit(Z, rng)
            self.fit_seconds_[fam] = time.perf_counter() - t
            if self.verbose:
                print(f"  [scf] {fam:10s} {self.fit_seconds_[fam]:6.1f}s", flush=True)
            self.encoders_.append(enc)
        return self

    def _space(self, X):
        X = np.asarray(X, dtype=np.float32)
        Z = self.pca_.transform(X) if self.pca_ is not None else X
        return np.ascontiguousarray(Z, dtype=np.float32)

    # ------------------------------------------------------------ transform
    def transform_blocks(self, X) -> list[Block]:
        Z = self._space(X)
        blocks = []
        for enc in self.encoders_:
            blocks.extend(enc.transform(Z))
        return blocks

    def transform(self, X) -> sp.csr_matrix:
        blocks = self.transform_blocks(X)
        mats = [sp.csr_matrix(b.matrix) for b in blocks]
        self.groups_ = []
        start = 0
        for b, m in zip(blocks, mats):
            self.groups_.append({"family": b.family, "k": b.k, "tag": b.tag,
                                 "start": start, "stop": start + m.shape[1]})
            start += m.shape[1]
        if self.include_raw:
            mats.append(sp.csr_matrix(np.asarray(X, dtype=np.float32) / 3.0))  # standardized raw, ~[-1,1]
            self.groups_.append({"family": "raw", "k": 0, "tag": "raw",
                                 "start": start, "stop": start + X.shape[1]})
        return sp.hstack(mats, format="csr", dtype=np.float32)

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def n_blocks(self) -> int:
        return len(self.groups_)
