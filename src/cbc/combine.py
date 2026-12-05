"""Ways of combining a bank of partitions beyond concatenation.

stack      concatenate the codes (SCF): an additive model over partitions
consensus  one partition from the bank's co-association structure. For hard codes
           ||Phi(x) - Phi(x')||^2 = 2(M - k_Pi(x, x')), so k-means on the hard code *is* clustering by
           co-association (evidence accumulation), done without an n x n matrix
crossed    intersections of pairs of coarse partitions from different families: cells of the common
           refinement, i.e. the pairwise interactions an additive model over partitions cannot express
"""

from __future__ import annotations

import itertools

import numpy as np
import scipy.sparse as sp
from sklearn.cluster import MiniBatchKMeans

from .encoders import onehot


class Consensus:
    """k-means on the (hard) stacked code, at one or more k."""

    def __init__(self, ks=(64,), seed=0):
        self.ks, self.seed = list(ks), seed

    def fit(self, H: sp.csr_matrix):
        self.models = [(k, MiniBatchKMeans(k, batch_size=4096, n_init=3, random_state=self.seed + k).fit(H))
                       for k in self.ks if k < H.shape[0] // 4]
        return self

    def transform(self, H):
        return [(f"consensus:k={k}", onehot(m.predict(H), k)) for k, m in self.models]


class Crossed:
    """One-hot of (cell in partition a, cell in partition b) for pairs from different families.

    Only combinations seen in training get a column; unseen ones encode to an all-zero row.
    """

    def __init__(self, max_k=32):
        self.max_k = max_k

    def fit(self, labels: dict[str, np.ndarray], families: dict[str, str]):
        # only partitions with at most max_k cells are crossed, so the product stays small
        tags = [t for t in labels if t in families and int(labels[t].max()) + 1 <= self.max_k]
        self.pairs = []
        for a, b in itertools.combinations(tags, 2):
            if families[a] == families[b]:
                continue
            kb = int(labels[b].max()) + 1
            code = labels[a].astype(np.int64) * kb + labels[b]
            self.pairs.append((a, b, kb, np.unique(code)))  # sorted codes seen in training; column = position
        return self

    def transform(self, labels):
        out = []
        for a, b, kb, uniq in self.pairs:
            lb = labels[b].astype(np.int64)
            code = np.where(lb < kb, labels[a].astype(np.int64) * kb + lb, -1)  # a cell unseen in training
            pos = np.minimum(np.searchsorted(uniq, code), len(uniq) - 1)
            col = np.where(uniq[pos] == code, pos, -1)  # combinations unseen in training get no column
            rows = np.flatnonzero(col >= 0)
            M = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, col[rows])), shape=(len(code), len(uniq)))
            out.append((f"crossed:{a}x{b}", M))
        return out


def hard_labels(F: sp.csr_matrix, groups: list[dict], keep) -> dict[str, np.ndarray]:
    """Cell index per row for every hard block selected by ``keep``."""
    return {g["tag"]: np.asarray(F[:, g["start"]:g["stop"]].argmax(axis=1)).ravel()
            for g in groups if keep(g)}
