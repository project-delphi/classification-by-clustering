"""E18 (v5) - read-outs that select: ridge, lasso, elastic net and group lasso on one stacked code.

Ridge (L2) is the paper's read-out and a kernel machine (Proposition 1). Lasso (L1) keeps single cells. The elastic
net mixes both, sharing weight among the strongly correlated cells of nested and overlapping partitions. The
group lasso keeps or drops whole clusterings (one group per block of the code, spanning every class), which is
multiple kernel learning over the blocks' kernels; a dropped block need not be computed at prediction time, so we
also record which blocks survive and what share of the bank's fitting time their families take.
All four use the same code and the same inner validation split. Ridge and lasso are the paper's read-outs (L-BFGS and
LIBLINEAR); the elastic net and the group lasso share one proximal-gradient solver and one grid of six penalties
relative to each problem's lam_max, and the rows record whether that solver converged.
"""

from __future__ import annotations

import numpy as np

from .. import data
from ..heads import GL_GRID, GroupLasso, select_and_fit
from ..methods import FeatureCache
from ..metrics import full_metrics
from .common import cap_split, fit_eval_l2

PENALTIES = ["l2", "l1", "en", "gl"]
EN_L1_RATIO = 0.5  # the elastic net's mix of L1 and L2, as in heads.linear_head


def tasks(cfg):
    c = cfg["readouts"]
    return [{"dataset": d, "seed": s} for d in c["datasets"] for s in c["seeds"]]


def _base_family(fam: str) -> str:
    return fam[:-4] if fam.endswith("-tri") else fam  # the triangle block comes from the same k-means fit


def run(task, cfg):
    ds = data.load(task["dataset"], cfg.get("max_n", "default"))
    seed = task["seed"]
    split = cap_split(data.split_dataset(ds, seed), seed)
    f, Ftr, Fte, _, groups = FeatureCache(pca_dim=cfg.get("pca_dim", 64)).scf(split, seed)
    rows = []
    for pen in cfg["readouts"].get("penalties", PENALTIES):
        if pen in ("l2", "l1"):
            rows.append({**fit_eval_l2(Ftr, split.y_train, Fte, split, seed, penalty=pen), "penalty": pen})
            continue
        warm: dict = {}
        grp, l1r = (groups, 1.0) if pen == "gl" else ("elementwise", EN_L1_RATIO)
        sel = select_and_fit(lambda r, grp=grp, l1r=l1r, warm=warm: GroupLasso(grp, split.task, r, l1_ratio=l1r, warm=warm),
                             GL_GRID, Ftr, split.y_train, split.task, seed, metric=split.metric)
        m = full_metrics(split.task, split.y_test, sel.model, Fte, split.y_std, split.metric)
        row = {**m, "penalty": pen, "param": sel.param, "val_score": sel.val_score, "head_seconds": sel.fit_seconds,
               "n_features": int(Ftr.shape[1]), "n_iter": int(sel.model.n_iter_), "converged": bool(sel.model.converged_),
               "nnz_cols": int((np.abs(sel.model.W_).sum(axis=1) > 0).sum())}
        if pen == "gl":
            kept = sel.model.group_norms_ > 0
            fams = sorted({_base_family(g["family"]) for g, k in zip(groups, kept, strict=True) if k})
            secs = f.fit_seconds_
            row.update(groups_kept=int(kept.sum()), groups=len(groups),
                       cols_kept=int(sum(g["stop"] - g["start"] for g, k in zip(groups, kept, strict=True) if k)),
                       families_kept=fams, kept_tags=[g["tag"] for g, k in zip(groups, kept, strict=True) if k],
                       fit_seconds_kept_share=float(sum(secs.get(fm, 0.0) for fm in fams) / max(sum(secs.values()), 1e-9)))
        rows.append(row)
    for r in rows:
        r.update(dataset=ds.name, task=ds.task, seed=seed, n_train=len(split.y_train))
    return rows
