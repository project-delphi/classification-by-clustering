"""E0 - 2-D toy problems: decision surfaces, partitions, and stack growth.

Writes ``results/arrays/toy_<name>.npz`` containing the evaluation grid,
predicted probabilities of each method, the label map of every partition in
the bank (coarsest first), and the decision surface obtained when the first i blocks
are stacked (used for the figure and for the microsite's 3-D tower).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.datasets import make_circles, make_moons
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ..data import _spirals
from ..heads import linear_head, select_and_fit
from ..methods import _RFFModel
from ..stack import RANDOM_TRIANGLE_BANK, ClusterStackFeaturizer

GRID = 160
TOY_BANK = {
    "kmeans": {"ks": [8, 32, 128]},
    "gmm": {"ks": [8, 32]},
    "bisecting": {"ks": [16, 64]},
    "ward": {"ks": [16, 64]},
    "spectral": {"ks": [16, 48]},
    "hdbscan": {"min_cluster_sizes": [15]},
    "birch": {"ks": [32]},
    "rp-kmeans": {"k": 16, "n_members": 2, "dim": 1},
}


def _checker(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(n, 2))
    y = ((np.floor(X[:, 0]) + np.floor(X[:, 1])) % 2).astype(int)
    return X, y


def _toys():
    return {
        "spirals": _spirals(n=3000, seed=1),
        "moons": make_moons(3000, noise=0.25, random_state=0),
        "circles": make_circles(3000, noise=0.12, factor=0.45, random_state=0),
        "checkerboard": _checker(),
    }


def tasks(cfg):
    return [{"toy": t} for t in _toys()]


def run(task, cfg):
    name = task["toy"]
    X, y = _toys()[name]
    X = StandardScaler().fit_transform(X).astype(np.float32)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    lo, hi = X.min(0) - 0.3, X.max(0) + 0.3
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], GRID), np.linspace(lo[1], hi[1], GRID))
    G = np.c_[gx.ravel(), gy.ravel()].astype(np.float32)

    f = ClusterStackFeaturizer(TOY_BANK, pca_dim=None, random_state=0).fit(Xtr)
    Ftr, Fte, FG = f.transform(Xtr), f.transform(Xte), f.transform(G)
    groups = f.groups_
    blocks = f.transform_blocks(G)
    labels = np.stack([np.asarray(sp.csr_matrix(b.matrix).argmax(axis=1)).ravel() for b in blocks])

    def l2(A, B, C):
        sel = select_and_fit(lambda p: linear_head("classification", "l2", p, 0), [0.1, 1, 10, 100], A, ytr,
                             "classification", 0)
        return sel.model.score(B, yte), sel.model.predict_proba(C)[:, 1]

    out, rows = {}, []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        acc, out["linear"] = l2(Xtr, Xte, G)
        rows.append({"method": "linear_l2", "accuracy": acc})
        k0 = [g for g in groups if g["tag"] == "kmeans:k=32:s=0"][0]
        sl = slice(k0["start"], k0["stop"])
        acc, out["kmeans32"] = l2(Ftr[:, sl], Fte[:, sl], FG[:, sl])
        rows.append({"method": "kmeans32_l2", "accuracy": acc})
        acc, out["scf"] = l2(Ftr, Fte, FG)
        rows.append({"method": "scf_l2", "accuracy": acc})
        # RTC: the same read-out on triangle codes around random training points, with no clustering fitted
        # (the site's hero figure sets it beside the clustering bank)
        r = ClusterStackFeaturizer(RANDOM_TRIANGLE_BANK, pca_dim=None, random_state=0).fit(Xtr)
        acc, out["rtc"] = l2(r.transform(Xtr), r.transform(Xte), r.transform(G))
        rows.append({"method": "rsc_l2", "accuracy": acc})
        rff = select_and_fit(lambda p: _RFFModel("classification", p, 10.0, Ftr.shape[1], 0, {}),
                             [0.5, 2.0, 8.0], Xtr, ytr, "classification", 0).model
        out["rff"] = rff.predict_proba(G)[:, 1]
        rows.append({"method": "rff_l2", "accuracy": float((rff.predict(Xte) == yte).mean())})
        hgb = HistGradientBoostingClassifier(random_state=0).fit(Xtr, ytr)
        out["hgb"] = hgb.predict_proba(G)[:, 1]
        rows.append({"method": "hgb", "accuracy": float(hgb.score(Xte, yte))})
        # cumulative stack, coarse partitions first: surface after the first i blocks. Ordering by number of
        # cells separates "more partitions" from "smaller cells" when the stack is shown growing.
        order = sorted(range(len(groups)), key=lambda i: groups[i]["stop"] - groups[i]["start"])
        cum, cum_acc, cols = [], [], []
        for i in order:
            cols.extend(range(groups[i]["start"], groups[i]["stop"]))
            a, p = l2(Ftr[:, cols], Fte[:, cols], FG[:, cols])
            cum.append(p)
            cum_acc.append(a)
    arrdir = Path(cfg.get("results_dir", "results")) / "arrays"
    arrdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        arrdir / f"toy_{name}.npz", gx=gx, gy=gy, Xtr=Xtr, ytr=ytr, labels=labels[order].astype(np.int16),
        tags=np.array([groups[i]["tag"] for i in order]), cells=np.array([groups[i]["stop"] - groups[i]["start"] for i in order]), cum=np.array(cum, dtype=np.float32),
        cum_acc=np.array(cum_acc), **{f"p_{k}": v.astype(np.float32) for k, v in out.items()},
    )
    for r in rows:
        r.update(toy=name, accuracy=float(r["accuracy"]))
    return rows
