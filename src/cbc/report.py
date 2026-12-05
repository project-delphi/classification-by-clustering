"""Aggregate raw results into tables, figures, the paper's macros and site data.

Outputs (paths relative to the repository root):
  <results_dir>/*.csv, summary.json          tidy aggregates
  paper/figures/*.{pdf,png}, site/assets/img  figures (PDF for the paper PDF, PNG for HTML and the site)
  paper/tables/*.{tex,md}                     tables: LaTeX tabular for the PDF, pipe tables for HTML
  _variables.yml                              every number quoted in the paper, read by Quarto's {{< var >}}
  site/data/*.json                           microsite data (3-D scenes, charts)
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: E402,F401
import numpy as np
import pandas as pd

from . import stats, style
from .data import REGISTRY
from .methods import PRETTY

ROOT = Path.cwd()
FIG_PDF = ROOT / "paper" / "figures"
FIG_PNG = ROOT / "site" / "assets" / "img"
TAB = ROOT / "paper" / "tables"
SITE_DATA = ROOT / "site" / "data"

MAIN_METHODS = ["scf_local_l2", "scf_raw_l2", "scf_l2", "scf_l1", "linear_l2", "linear_l1",
                "kmeans_l2", "rff_l2", "knn", "rf", "hgb"]
LINEAR_HEAD = {"scf_local_l2", "scf_raw_l2", "scf_l2", "scf_l1", "linear_l2", "linear_l1", "kmeans_l2", "rff_l2"}
DS_PRETTY = {
    "iris": "Iris", "wine": "Wine", "breast_cancer": "Breast cancer", "digits": "Digits",
    "spirals": "Two spirals", "phoneme": "Phoneme", "letter": "Letter", "adult": "Adult",
    "higgs": "HIGGS", "covertype": "Covertype", "fashion_mnist": "Fashion-MNIST",
    "diabetes": "Diabetes", "friedman1": "Friedman-1", "kin8nm": "kin8nm",
    "california": "California", "superconduct": "Superconduct", "year": "MSD Year",
}


# --------------------------------------------------------------------------- io


def load_rows(results_dir: Path, exp: str) -> list[dict]:
    rows = []
    for f in sorted(glob.glob(str(results_dir / "raw" / exp / "*.json"))):
        d = json.loads(Path(f).read_text())
        if d.get("status") == "ok":
            rows.extend(d["rows"])
    return rows


def save(fig, name: str):
    FIG_PDF.mkdir(parents=True, exist_ok=True)
    FIG_PNG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PDF / f"{name}.pdf")
    fig.savefig(FIG_PDF / f"{name}.png", dpi=200)
    fig.savefig(FIG_PNG / f"{name}.png", dpi=200)
    plt.close(fig)


def dsorder(names):
    keys = list(REGISTRY)
    return sorted(names, key=lambda n: (REGISTRY[n].task != "classification", REGISTRY[n].difficulty != "easy",
                                        keys.index(n)))


# ------------------------------------------------------------------- benchmark


def benchmark_tables(df: pd.DataFrame, out: dict):
    g = df.groupby(["dataset", "method"])["score"]
    mean, std = g.mean().unstack(), g.std().unstack().fillna(0)
    methods = [m for m in MAIN_METHODS if m in mean.columns]
    mean, std = mean[methods], std[methods]
    order = dsorder(mean.index)
    mean, std = mean.loc[order], std.loc[order]
    out["mean"], out["std"] = mean, std
    TAB.mkdir(parents=True, exist_ok=True)
    cols = methods
    tex = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
           " & ".join([r"\textbf{Dataset}"] + [r"\rotatebox{70}{%s}" % PRETTY[m] for m in cols]) + r" \\"]
    md = ["| Dataset | " + " | ".join(PRETTY[m] for m in cols) + " |", "|:--" + "|--:" * len(cols) + "|"]
    for task, label in (("classification", "Classification (accuracy)"), ("regression", "Regression ($R^2$)")):
        rows = [d for d in order if REGISTRY[d].task == task]
        if not rows:
            continue
        tex += [r"\midrule", r"\multicolumn{%d}{@{}l}{\emph{%s}} \\" % (len(cols) + 1, label), r"\midrule"]
        md.append("| ***" + label + "*** |" + " |" * len(cols))
        prev = None
        for d in rows:
            diff = REGISTRY[d].difficulty
            if prev is not None and diff != prev:
                tex.append(r"\cmidrule(l){1-%d}" % (len(cols) + 1))
            prev = diff
            best = mean.loc[d, cols].max()
            best_lin = mean.loc[d, [c for c in cols if c in LINEAR_HEAD]].max()
            tcells, mcells = [], []
            for m in cols:
                v = mean.loc[d, m]
                s = f"{v:.3f}".replace("0.", ".", 1) if abs(v) < 1 else f"{v:.2f}"
                if np.isclose(v, best):
                    tcells.append(r"\textbf{" + s + "}")
                    mcells.append(f"**{s}**")
                elif m in LINEAR_HEAD and np.isclose(v, best_lin):
                    tcells.append(r"\underline{" + s + "}")
                    mcells.append(f"[{s}]{{.underline}}")
                else:
                    tcells.append(s)
                    mcells.append(s)
            easy = diff == "easy"
            tex.append(DS_PRETTY[d] + (r"$^\dagger$" if easy else "") + " & " + " & ".join(tcells) + r" \\")
            md.append(f"| {DS_PRETTY[d]}{'†' if easy else ''} | " + " | ".join(mcells) + " |")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "benchmark.tex").write_text("\n".join(tex) + "\n")
    (TAB / "benchmark.md").write_text("\n".join(md) + "\n")


def gap_closure(mean: pd.DataFrame) -> pd.DataFrame:
    """(score - linear) / (best_tree - linear): share of the nonlinear gap a method closes."""
    ref = mean[["rf", "hgb"]].max(axis=1)
    lin = mean["linear_l2"]
    gap = (ref - lin).where((ref - lin) > 0.005)
    return mean.sub(lin, axis=0).div(gap, axis=0)


def fig_benchmark(mean: pd.DataFrame, std: pd.DataFrame, out: dict):
    gc = gap_closure(mean).dropna(how="all")
    order = [d for d in dsorder(gc.index)]
    show = [("linear_l2", "Linear L2"), ("rff_l2", "RFF + L2 (same width)"),
            ("scf_l2", "SCF + L2"), ("scf_local_l2", "SCF-local + L2"), ("hgb", "Gradient boosting")]
    fig, ax = plt.subplots(figsize=(6.6, 0.26 * len(order) + 1.1))
    y = np.arange(len(order))[::-1]
    ax.axvline(0, color=style.AXIS, lw=1)
    ax.axvline(1, color=style.AXIS, lw=1, ls=(0, (2, 2)))
    colors = {"linear_l2": style.GRAY, "rff_l2": style.ORANGE, "scf_l2": "#84b9f3", "scf_local_l2": style.BLUE,
              "hgb": style.AQUA}
    for m, lab in show:
        v = gc.loc[order, m].clip(-0.6, 1.25)
        ax.scatter(v, y, s=34 if m.startswith("scf") else 26, color=colors[m], marker=style.METHOD_MARKER[m],
                   label=lab, zorder=3, edgecolor="white", linewidth=0.8)
    for yi, d in zip(y, order):
        ax.plot([gc.loc[d, "scf_l2"], gc.loc[d, "scf_local_l2"]], [yi, yi], color="#cce3fd", lw=3, zorder=1)
    ax.set_yticks(y, [DS_PRETTY[d] + (" (reg)" if REGISTRY[d].task == "regression" else "") for d in order])
    ax.set_xlabel("share of the linear-to-tree gap closed   (0 = linear L2,  1 = best of RF / GBDT)")
    ax.set_xlim(-0.65, 1.3)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=5, handletextpad=0.2, columnspacing=1.0)
    save(fig, "fig_benchmark")
    out["gap"] = gc


def fig_cd(mean: pd.DataFrame, out: dict):
    methods = [m for m in MAIN_METHODS if m in mean.columns]
    tab = mean[methods].dropna()
    ranks = stats.average_ranks(tab)
    k, n = len(methods), len(tab)
    cd = stats.nemenyi_cd(k, n)
    fr = stats.friedman(tab)
    out["ranks"], out["cd"], out["friedman"] = ranks, cd, fr
    lo, hi = 1, k
    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    ax.set_xlim(lo - 0.3, hi + 0.3)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.plot([lo, hi], [0.82, 0.82], color=style.INK2, lw=1)
    for r in range(lo, hi + 1):
        ax.plot([r, r], [0.82, 0.85], color=style.INK2, lw=1)
        ax.text(r, 0.88, str(r), ha="center", va="bottom", fontsize=7.5, color=style.INK2)
    ax.plot([lo, lo + cd], [0.98, 0.98], color=style.INK, lw=1.5)
    ax.text(lo + cd / 2, 1.0, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=7.5)
    items = list(ranks.items())
    half = (len(items) + 1) // 2
    for i, (m, r) in enumerate(items):
        left = i < half
        yy = 0.72 - 0.11 * (i if left else len(items) - 1 - i)
        xx = lo - 0.25 if left else hi + 0.25
        c = style.METHOD_COLOR.get(m, style.GRAY)
        c = c if c != style.GRAY else style.INK2
        ax.plot([r, r, xx], [0.82, yy, yy], color=c, lw=1)
        ax.text(xx + (-0.05 if left else 0.05), yy, f"{PRETTY[m]}  {r:.2f}" if left else f"{r:.2f}  {PRETTY[m]}",
                ha="right" if left else "left", va="center", fontsize=7.5, color=style.INK)
    # cliques: maximal groups whose rank range < CD
    rv = ranks.to_numpy()
    cliques = []
    for i in range(len(rv)):
        j = i
        while j + 1 < len(rv) and rv[j + 1] - rv[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    for ci, (i, j) in enumerate(cliques):
        yy = 0.77 - 0.035 * ci
        ax.plot([rv[i] - 0.03, rv[j] + 0.03], [yy, yy], color=style.INK, lw=2.2, solid_capstyle="round")
    ax.text(lo - 0.3, 0.02, f"Friedman $\\chi^2$ = {fr['chi2']:.1f}, p = {fr['p']:.1e};  N = {n} datasets, "
            f"Nemenyi $\\alpha$ = 0.05", fontsize=7, color=style.INK2)
    save(fig, "fig_cd")


def fig_pareto(df: pd.DataFrame, mean: pd.DataFrame, out: dict):
    big = [d for d in mean.index if REGISTRY[d].difficulty == "hard"]
    t = df[df.dataset.isin(big)].groupby("method")["fit_seconds"].median()
    gc = gap_closure(mean.loc[big]).median()
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    for m in MAIN_METHODS:
        if m not in t:
            continue
        c = style.METHOD_COLOR[m]
        ax.scatter(t[m], gc[m], color=c, marker=style.METHOD_MARKER[m], s=40, zorder=3, edgecolor="white", lw=0.8)
        off = {"scf_l2": (-4, -9), "scf_l1": (5, 1)}.get(m, (4, 3))
        ha = "right" if off[0] < 0 else "left"
        ax.annotate(PRETTY[m], (t[m], gc[m]), xytext=off, textcoords="offset points", fontsize=6.5, color=style.INK,
                    ha=ha)
    ax.set_xscale("log")
    ax.set_xlabel("median fit time incl. model selection [s] (hard datasets)")
    ax.set_ylabel("median gap closed")
    save(fig, "fig_pareto")
    out["pareto_time"], out["pareto_gap"] = t, gc
    scf = df[df.dataset.isin(big) & (df.method == "scf_l2")]
    out["scf_feat_sec"], out["scf_head_sec"] = scf["feat_seconds"].median(), scf["head_seconds"].median()


def fig_attribution(df: pd.DataFrame, out: dict):
    rows = []
    for _, r in df[df.method == "scf_l1"].iterrows():
        for a in r["attribution"]:
            rows.append({"dataset": r["dataset"], "family": a["family"], "k": a["k"], "mass": a["mass"]})
    if not rows:
        return
    a = pd.DataFrame(rows)
    fam = a.groupby(["dataset", "family"])["mass"].sum().unstack().fillna(0)
    fam = fam.div(fam.sum(axis=1), axis=0)
    fam = fam.loc[[d for d in dsorder(fam.index) if REGISTRY[d].difficulty == "hard"]]
    famorder = [f for f in ["kmeans", "kmeans-tri", "bisecting", "rp-kmeans", "gmm", "ward", "birch",
                            "spectral", "hdbscan"] if f in fam.columns]
    fam = fam[famorder]
    # granularity: mass by k bucket
    a["kb"] = pd.cut(a["k"], [0, 12, 40, 160, 10_000], labels=["k≤12", "13–40", "41–160", ">160"])
    gran = a.groupby(["dataset", "kb"], observed=False)["mass"].sum().unstack().fillna(0)
    gran = gran.div(gran.sum(axis=1), axis=0).loc[fam.index]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={"width_ratios": [9, 4]})
    cm = style.sequential_cmap()
    for ax, M, title in ((ax1, fam, "share of |coef| mass by clustering family"),
                         (ax2, gran, "…by granularity")):
        im = ax.imshow(M.to_numpy(), cmap=cm, vmin=0, vmax=max(0.35, M.to_numpy().max()), aspect="auto")
        ax.set_xticks(range(M.shape[1]), list(M.columns), rotation=40, ha="right")
        ax.set_yticks(range(M.shape[0]), [DS_PRETTY[d] for d in M.index] if ax is ax1 else [])
        ax.grid(False)
        ax.set_title(title, loc="left")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.iat[i, j]
                ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=6.3,
                        color="white" if v > 0.22 else style.INK2)
    fig.colorbar(im, ax=[ax1, ax2], shrink=0.8, label="share (L1 read-out)", pad=0.01)
    save(fig, "fig_attribution")
    out["attr_family"], out["attr_gran"] = fam, gran


# ------------------------------------------------------------------ analyses


def fig_ablation(rows, out):
    if not rows:
        return
    a = pd.DataFrame(rows)
    m = a.groupby(["dataset", "variant"])["score"].mean().unstack()
    delta = m.sub(m["full"], axis=0)
    only = [c for c in delta.columns if c.startswith("only:")]
    drop = [c for c in delta.columns if c.startswith("drop:")]
    other = [c for c in ["hard-only", "soft-only", "coarse", "fine"] if c in delta.columns]
    cols = only + drop + other
    D = delta[cols].loc[dsorder(delta.index)]
    fig, ax = plt.subplots(figsize=(6.8, 2.3))
    lim = max(0.02, np.nanpercentile(np.abs(D.to_numpy()), 95))
    im = ax.imshow(D.to_numpy(), cmap=style.diverging_cmap(), vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(cols)), [c.replace("only:", "only ").replace("drop:", "drop ") for c in cols],
                  rotation=55, ha="right")
    ax.set_yticks(range(len(D)), [DS_PRETTY[d] for d in D.index])
    ax.grid(False)
    for x in (len(only) - 0.5, len(only) + len(drop) - 0.5):
        ax.axvline(x, color="white", lw=3)
    for i in range(D.shape[0]):
        for j in range(D.shape[1]):
            v = D.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{100 * v:+.1f}".replace("+0.0", "0").replace("-0.0", "0"), ha="center",
                        va="center", fontsize=5.6, color="white" if abs(v) > 0.6 * lim else style.INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.01, label="Δ score vs full bank (×100)")
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:+.0f}"))
    save(fig, "fig_ablation")
    out["ablation"] = D
    out["ablation_full"] = m["full"]


def _n_hard_blocks() -> int:
    """Number of hard (one-hot) partitions in DEFAULT_BANK, for placing the ablation's hard-only point."""
    from .stack import DEFAULT_BANK

    n = 0
    for fam, c in DEFAULT_BANK.items():
        if fam == "gmm":
            continue
        n += len(c.get("ks", c.get("min_cluster_sizes", []))) or c.get("n_members", 1)
    return n


def fig_scaling(rows, out, ablation_rows=None):
    if not rows:
        return
    s = pd.DataFrame(rows)
    hard_only = None
    if ablation_rows:
        ab = pd.DataFrame(ablation_rows)
        hard_only = ab[ab.variant == "hard-only"].groupby("dataset")["score"].mean()
    dsets = dsorder(s.dataset.unique())
    fig, axes = plt.subplots(1, len(dsets), figsize=(6.8, 2.1), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, dsets):
        sd = s[s.dataset == d]
        for mode, c, mk in (("homogeneous", style.GRAY, "o"), ("multiscale", style.ORANGE, "s"),
                            ("heterogeneous", style.BLUE, "D")):
            g = sd[sd["mode"] == mode].groupby("M")["score"].agg(["mean", "std"]).reset_index()
            ax.plot(g["M"], g["mean"], color=c, marker=mk, ms=3.5, lw=1.6, label=mode)
            ax.fill_between(g["M"], g["mean"] - g["std"], g["mean"] + g["std"], color=c, alpha=0.15, lw=0)
        het = sd[sd["mode"] == "heterogeneous"]
        if "last_family" in het:
            step = het[het["last_family"] == "kmeans-tri"].groupby("M")["score"].mean()
            if len(step):
                ax.text(step.index[0] * 0.9, step.iloc[0], "+ soft k-means ", ha="right", va="bottom",
                        fontsize=6, color=style.BLUE)
        if hard_only is not None and d in hard_only:
            ax.scatter([_n_hard_blocks()], [hard_only[d]], s=26, marker="D", facecolor="white",
                       edgecolor=style.BLUE, lw=1.2, zorder=4, label="all hard families")
        ax.set_xscale("log", base=2)
        ax.set_title(DS_PRETTY[d], loc="left")
        ax.set_xlabel("# stacked partitions M")
    axes[0].set_ylabel("test score")
    axes[0].legend(loc="lower right", fontsize=6.5, handlelength=1.2)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_scaling")
    out["scaling"] = s.groupby(["dataset", "mode", "M"])["score"].mean()


LE_SHOW = [("scf_l2", "SCF + L2 (clusters see all X)", style.BLUE, "o", "-"),
           ("rff_l2", "RFF + L2", style.ORANGE, "s", "-"),
           ("hgb", "Gradient boosting", style.AQUA, "^", "-"),
           ("knn", "kNN", style.GRAY, "P", (0, (3, 2))),
           ("linear_l2", "Linear L2", style.GRAY, "x", "-")]


def fig_label_eff(rows, out):
    if not rows:
        return
    le = pd.DataFrame(rows)
    dsets = dsorder(le.dataset.unique())
    fig, axes = plt.subplots(1, len(dsets), figsize=(6.8, 2.3))
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, dsets):
        sd = le[le.dataset == d]
        for m, lab, c, mk, ls in LE_SHOW:
            g = sd[sd.method == m].groupby("n_labelled")["score"].agg(["mean", "std"]).reset_index()
            if g.empty:
                continue
            ax.plot(g["n_labelled"], g["mean"], color=c, marker=mk, ms=3.5, lw=1.6, ls=ls, label=lab)
            ax.fill_between(g["n_labelled"], g["mean"] - g["std"], g["mean"] + g["std"], color=c, alpha=0.12, lw=0)
        ax.set_xscale("log")
        ax.set_title(DS_PRETTY[d] + (" (R²)" if REGISTRY[d].task == "regression" else ""), loc="left")
        ax.set_xlabel("# labelled examples")
    axes[0].set_ylabel("test score")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=5, fontsize=7)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_label_eff")
    out["label_eff"] = le.groupby(["dataset", "method", "fraction"])["score"].mean()


def fig_sparsity(rows, out):
    if not rows:
        return
    sp_ = pd.DataFrame(rows)
    dsets = dsorder(sp_.dataset.unique())
    fig, axes = plt.subplots(2, len(dsets), figsize=(6.8, 3.6), sharex="col",
                             gridspec_kw={"height_ratios": [1.1, 1]})
    axes = np.atleast_2d(axes).reshape(2, -1)
    groups = list(style.GROUP_COLOR)
    for j, d in enumerate(dsets):
        # a model with < 2 active cells has no meaningful family mix; leave it out of both panels
        sd = sp_[(sp_.dataset == d) & (sp_["nnz"] >= 2)].sort_values("nnz")
        ax = axes[0, j]
        ax.plot(sd["nnz"].clip(lower=1), sd["score"], color=style.BLUE, marker="o", ms=3)
        ax.set_xscale("log")
        ax.set_title(DS_PRETTY[d], loc="left")
        if j == 0:
            ax.set_ylabel("test score")
        shares = []
        for _, r in sd.iterrows():
            gm = {g: 0.0 for g in groups}
            for a in r["attribution"]:
                gm[style.FAMILY_GROUP.get(a["family"], "raw / gated")] += a["mass"]
            shares.append(gm)
        S = pd.DataFrame(shares)
        S = S.div(S.sum(axis=1).replace(0, 1), axis=0)
        x = sd["nnz"].clip(lower=1).to_numpy()
        ax2 = axes[1, j]
        ax2.stackplot(x, *[S[g] for g in groups], colors=[style.GROUP_COLOR[g] for g in groups],
                      labels=groups, alpha=0.9, edgecolor="white", linewidth=0.6)
        ax2.set_xscale("log")
        ax2.set_ylim(0, 1)
        ax2.set_xlabel("# active cluster cells")
        if j == 0:
            ax2.set_ylabel("|coef| share")
    h, lab = axes[1, 0].get_legend_handles_labels()
    fig.legend(h[:4], lab[:4], loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=4)
    fig.tight_layout(h_pad=0.4, w_pad=0.6, rect=(0, 0.04, 1, 1))
    save(fig, "fig_sparsity")
    out["sparsity"] = sp_


# ----------------------------------------------------------------------- toy


def fig_toy(results_dir: Path, rows, out):
    arr = {p.stem.replace("toy_", ""): np.load(p) for p in sorted((results_dir / "arrays").glob("toy_*.npz"))}
    if not arr:
        return
    acc = pd.DataFrame(rows).set_index(["toy", "method"])["accuracy"] if rows else None
    toys = [t for t in ["spirals", "checkerboard", "circles", "moons"] if t in arr]
    cols = [("linear", "linear_l2", "Linear L2"), ("kmeans32", "kmeans32_l2", "k-means(32) + L2"),
            ("rff", "rff_l2", "RFF + L2"), ("hgb", "hgb", "Grad. boosting"), ("scf", "scf_l2", "SCF + L2 (ours)")]
    fig, axes = plt.subplots(len(toys), len(cols), figsize=(6.8, 1.42 * len(toys)))
    cm = style.diverging_cmap()
    for i, t in enumerate(toys):
        z = arr[t]
        n = z["gx"].shape[0]
        sub = np.random.default_rng(0).choice(len(z["ytr"]), 500, replace=False)
        for j, (key, mkey, title) in enumerate(cols):
            ax = axes[i, j]
            P = z[f"p_{key}"].reshape(n, n)
            ax.contourf(z["gx"], z["gy"], P, levels=np.linspace(0, 1, 11), cmap=cm, alpha=0.9)
            ax.contour(z["gx"], z["gy"], P, levels=[0.5], colors=style.INK, linewidths=0.8)
            ax.scatter(z["Xtr"][sub, 0], z["Xtr"][sub, 1], c=np.where(z["ytr"][sub] == 1, style.BLUE, style.RED),
                       s=1.6, lw=0, alpha=0.8)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(j == len(cols) - 1)
                sp.set_color(style.BLUE)
                sp.set_linewidth(1.6)
            if acc is not None:
                ax.text(0.03, 0.04, f"{100 * acc.get((t, mkey), np.nan):.1f}%", transform=ax.transAxes,
                        fontsize=6.5, color=style.INK, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
            if i == 0:
                ax.set_title(title, fontsize=7.5)
            if j == 0:
                ax.set_ylabel(t, fontsize=7.5)
    fig.tight_layout(pad=0.2, w_pad=0.25, h_pad=0.25)
    save(fig, "fig_toy")

    # anatomy figure: partitions from several families + cumulative surfaces (spirals)
    z = arr["spirals"]
    tags = [str(t) for t in z["tags"]]
    n = z["gx"].shape[0]
    pick = ["kmeans:k=32:s=0", "gmm:k=8", "bisecting:k=16", "ward:k=16", "spectral:k=16", "hdbscan:mcs=15"]
    pick = [p for p in pick if p in tags][:6]
    steps = [0, 3, 7, len(tags) - 1]
    fig, axes = plt.subplots(2, 6, figsize=(6.8, 2.5))
    rng = np.random.default_rng(3)
    for j, p in enumerate(pick):
        lab = z["labels"][tags.index(p)].reshape(n, n)
        perm = rng.permutation(lab.max() + 1)
        axes[0, j].imshow(perm[lab] % 20, origin="lower", cmap="tab20", interpolation="nearest",
                          extent=(z["gx"].min(), z["gx"].max(), z["gy"].min(), z["gy"].max()), alpha=0.85)
        axes[0, j].set_title(p.split(":s=")[0].replace(":", " ").replace("mcs=", "mcs "), fontsize=7)
    cum_acc = z["cum_acc"]
    for j, sidx in enumerate(steps):
        ax = axes[1, j]
        ax.contourf(z["gx"], z["gy"], z["cum"][sidx].reshape(n, n), levels=np.linspace(0, 1, 11), cmap=cm)
        ax.contour(z["gx"], z["gy"], z["cum"][sidx].reshape(n, n), levels=[0.5], colors=style.INK, linewidths=0.7)
        ax.set_title(f"first {sidx + 1} block{'s' if sidx else ''}: {100 * cum_acc[sidx]:.0f}%", fontsize=7)
    ax = axes[1, 4]
    ax.plot(np.arange(1, len(cum_acc) + 1), 100 * cum_acc, color=style.BLUE, marker="o", ms=2.5, lw=1.4)
    ax.set_xlabel("# blocks", fontsize=7)
    ax.set_ylabel("test acc. %", fontsize=7)
    ax.tick_params(labelsize=6)
    axes[1, 5].axis("off")
    axes[1, 5].text(0, 0.5, "Top: individual\npartitions (cell\nidentity, arbitrary\ncolours).\nBottom: L2 read-out\nas blocks are\nstacked.",
                    fontsize=6.5, color=style.INK2, va="center")
    for ax in list(axes[0]) + list(axes[1, :4]):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.tight_layout(pad=0.2, w_pad=0.3, h_pad=0.6)
    save(fig, "fig_anatomy")
    out["toy_acc"] = acc
    out["toy_arrays"] = arr


# --------------------------------------------------------------------- site


def _r(a, nd=3):
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def site_data(out: dict, results_dir: Path):
    SITE_DATA.mkdir(parents=True, exist_ok=True)
    payload = {}
    if "mean" in out:
        mean, std = out["mean"], out["std"]
        payload["benchmark"] = {
            "methods": [{"id": m, "name": PRETTY[m]} for m in mean.columns],
            "datasets": [{"id": d, "name": DS_PRETTY[d], "task": REGISTRY[d].task, "difficulty": REGISTRY[d].difficulty}
                         for d in mean.index],
            "mean": {d: {m: (None if pd.isna(mean.loc[d, m]) else round(float(mean.loc[d, m]), 4)) for m in mean.columns}
                     for d in mean.index},
            "std": {d: {m: (None if pd.isna(std.loc[d, m]) else round(float(std.loc[d, m]), 4)) for m in std.columns}
                    for d in std.index},
        }
        if "ranks" in out:
            payload["ranks"] = {m: round(float(r), 3) for m, r in out["ranks"].items()}
            payload["cd"] = out["cd"]
        if "gap" in out:
            payload["gap"] = {d: {m: (None if pd.isna(v) else round(float(v), 3)) for m, v in r.items()}
                              for d, r in out["gap"].iterrows()}
    if "label_eff" in out:
        le = out["label_eff"].reset_index()
        payload["label_eff"] = {d: {m: _r(g.sort_values("fraction")[["fraction", "score"]].to_numpy(), 4)
                                    for m, g in gd.groupby("method")} for d, gd in le.groupby("dataset")}
    (SITE_DATA / "results.json").write_text(json.dumps(payload))

    # 3-D tower scene (spirals): partition label maps + cumulative surfaces, downsampled
    arr = out.get("toy_arrays", {})
    if "spirals" in arr:
        z = arr["spirals"]
        n = z["gx"].shape[0]
        step = max(1, n // 64)
        tags = [str(t) for t in z["tags"]]
        labels = [z["labels"][i].reshape(n, n)[::step, ::step] for i in range(len(tags))]
        cum = [c.reshape(n, n)[::step, ::step] for c in z["cum"]]
        sub = np.random.default_rng(0).choice(len(z["ytr"]), 900, replace=False)
        tower = {
            "grid": int(labels[0].shape[0]),
            "extent": [float(z["gx"].min()), float(z["gx"].max()), float(z["gy"].min()), float(z["gy"].max())],
            "tags": tags,
            "labels": [lb.astype(int).ravel().tolist() for lb in labels],
            "cum": [_r(c.ravel(), 3) for c in cum],
            "cum_acc": _r(z["cum_acc"], 4),
            "points": _r(z["Xtr"][sub], 3), "y": z["ytr"][sub].astype(int).tolist(),
        }
        (SITE_DATA / "tower.json").write_text(json.dumps(tower))
    helix_scene()


def helix_scene():
    """3-D scene: two interleaved noisy helices, clustered by four families, SCF read-out."""
    from .heads import linear_head
    from .stack import ClusterStackFeaturizer

    rng = np.random.default_rng(7)
    n = 2400
    t = rng.uniform(0, 4 * np.pi, n)
    cls = rng.integers(0, 2, n)
    r = 1.0 + 0.25 * np.sin(3 * t)
    X = np.c_[r * np.cos(t + np.pi * cls), r * np.sin(t + np.pi * cls), (t - 2 * np.pi) / 3.0]
    X += rng.normal(0, 0.12, X.shape)
    bank = {"kmeans": {"ks": [12, 48], "encoding": "both"}, "gmm": {"ks": [12]}, "ward": {"ks": [24]},
            "spectral": {"ks": [16]}, "hdbscan": {"min_cluster_sizes": [20]}}
    f = ClusterStackFeaturizer(bank, pca_dim=None, random_state=0).fit(X)
    F = f.transform(X)
    m = linear_head("classification", "l2", 10.0).fit(F, cls)
    p = m.predict_proba(F)[:, 1]
    lin = linear_head("classification", "l2", 10.0).fit(X, cls).predict_proba(X)[:, 1]
    layers = {}
    for b in f.transform_blocks(X):
        if b.family in ("kmeans", "gmm", "ward", "spectral", "hdbscan") and b.tag not in layers:
            M = b.matrix
            lab = np.asarray(M.argmax(axis=1)).ravel()
            layers[b.tag] = lab.astype(int).tolist()
    scene = {"points": _r(X, 3), "y": cls.astype(int).tolist(), "p_scf": _r(p, 3), "p_linear": _r(lin, 3),
             "acc_scf": float(((p > 0.5) == cls).mean()), "acc_linear": float(((lin > 0.5) == cls).mean()),
             "layers": layers}
    (SITE_DATA / "helix.json").write_text(json.dumps(scene))


# --------------------------------------------------------------------- macros


_DIGITS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six",
           "7": "Seven", "8": "Eight", "9": "Nine"}


def mk(s: str) -> str:
    """'scf_l2' -> 'ScfLTwo': a collision-free LaTeX macro fragment (letters only)."""
    s = "".join(f"_{_DIGITS[c]}_" if c.isdigit() else c for c in s)
    return "".join(ch for ch in s.title() if ch.isalpha())


def numbers_yml(out: dict, results_dir: Path):
    """Quarto variables ({{< var Name >}}) so the paper never hard-codes a number."""
    L = ["# auto-generated by `cbc report` -- do not edit"]

    def cmd(name, val):
        L.append(f"{name}: {json.dumps(str(val))}")

    def pct(x):
        return f"{100 * x:.1f}"

    if "mean" in out:
        mean = out["mean"]
        cmd("NDatasets", len(mean))
        cmd("NMethods", mean.shape[1])
        for d in mean.index:
            key = mk(d)
            for m in mean.columns:
                mkey = mk(m)
                v = mean.loc[d, m]
                if pd.notna(v):
                    cmd(f"S{key}{mkey}", pct(v) if REGISTRY[d].task == "classification" else f"{v:.3f}")
    if "ranks" in out:
        for m, r in out["ranks"].items():
            cmd("Rank" + mk(m), f"{r:.2f}")
        cmd("CD", f"{out['cd']:.2f}")
        cmd("FriedmanP", f"{out['friedman']['p']:.1e}")
    if "gap" in out:
        g = out["gap"]
        for m in g.columns:
            cmd("Gap" + mk(m), pct(g[m].median()))
        hard = [d for d in g.index if REGISTRY[d].difficulty == "hard"]
        cmd("GapHardScfLocal", pct(g.loc[hard, "scf_local_l2"].median()))
        cmd("GapHardRff", pct(g.loc[hard, "rff_l2"].median()))
        cmd("NScfBeatsRff", int((out["mean"]["scf_local_l2"] > out["mean"]["rff_l2"]).sum()))
        cmd("NScfBeatsLinear", int((out["mean"]["scf_local_l2"] > out["mean"]["linear_l2"]).sum()))
    if "wilcoxon" in out:
        for _, r in out["wilcoxon"].iterrows():
            mkey = mk(r["method"])
            cmd(f"WP{mkey}", f"{r['p_holm']:.2g}")
            cmd(f"WL{mkey}", f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}")
    if "label_eff" in out:
        le = out["label_eff"]
        for d in le.index.get_level_values(0).unique():
            key = mk(d)
            sd = le.loc[d]
            fr = sorted(sd.index.get_level_values(1).unique())
            for f in fr:
                for m in ("scf_l2", "rff_l2", "hgb", "linear_l2", "knn"):
                    if (m, f) in sd.index:
                        fk = {0.005: "Half", 0.01: "One", 0.02: "Two", 0.05: "Five", 0.1: "Ten", 0.25: "Quarter",
                              1.0: "Full"}.get(f, mk(f"{f:g}".replace(".", "p")))
                        mkey = mk(m)
                        v = sd.loc[(m, f)]
                        cmd(f"LE{key}{mkey}{fk}", pct(v) if REGISTRY[d].task == "classification" else f"{v:.3f}")
    if "ablation" in out:
        D = out["ablation"]
        for c in D.columns:
            ck = mk(c)
            cmd(f"Abl{ck}", f"{100 * D[c].mean():+.1f}")
        full = out["ablation_full"]
        for c in ("full", "hard-only", "soft-only", "only:kmeans", "only:kmeans-tri"):
            vals = full if c == "full" else D[c] + full
            for d, v in vals.items():
                cmd(f"AblRaw{mk(c)}{mk(d)}", pct(v) if REGISTRY[d].task == "classification" else f"{v:.3f}")
    if "scaling" in out:
        sc = out["scaling"]
        for (d, mode, M), v in sc.items():
            cmd(f"Scale{mk(mode)}{mk(d)}M{mk(str(int(M)))}",
                pct(v) if REGISTRY[d].task == "classification" else f"{v:.3f}")
    if "attr_family" in out:
        fam, gran = out["attr_family"], out["attr_gran"]
        top = fam.idxmax(axis=1)
        cmd("NAttrDatasets", len(fam))
        cmd("NAttrTriTop", int((top == "kmeans-tri").sum()))
        cmd("AttrTriMedian", f"{100 * fam['kmeans-tri'].median():.0f}")
        cmd("AttrFineMin", f"{100 * gran['>160'].min():.0f}")
        cmd("AttrFineMax", f"{100 * gran['>160'].max():.0f}")
        cmd("AttrGraphDensityMax", f"{100 * fam[[c for c in ('spectral', 'hdbscan') if c in fam]].sum(1).max():.0f}")
    if "toy_acc" in out and out["toy_acc"] is not None:
        for (t, m), v in out["toy_acc"].items():
            cmd("Toy" + mk(t + "_" + m), pct(v))
    if "pareto_time" in out:
        for m, v in out["pareto_time"].items():
            cmd("Time" + mk(m), f"{v:.0f}")
        cmd("TimeScfFeat", f"{out['scf_feat_sec']:.0f}")
        cmd("TimeScfHead", f"{out['scf_head_sec']:.0f}")
    VARS.parent.mkdir(parents=True, exist_ok=True)
    VARS.write_text("\n".join(L) + "\n")


def datasets_table():
    from .data import load

    tex = [r"\begin{tabular}{llrrrl}", r"\toprule",
           r"Dataset & Task & $n$ & $d$ & $C$ & Source \\", r"\midrule"]
    md = ["| Dataset | Task | $n$ | $d$ | $C$ | Source |", "|:--|:--|--:|--:|--:|:--|"]
    prev = None
    for name in dsorder(list(REGISTRY)):
        spec = REGISTRY[name]
        ds = load(name)
        grp = (spec.task, spec.difficulty)
        if prev is not None and grp != prev:
            tex.append(r"\midrule")
        prev = grp
        capped = bool(spec.max_n and ds.meta["n"] >= spec.max_n)
        easy = spec.difficulty == "easy"
        task = "clf" if spec.task == "classification" else "reg"
        n_classes = ds.n_classes if ds.n_classes else "--"
        tex.append(f"{DS_PRETTY[name]}{'$^\\dagger$' if easy else ''} & {task} & "
                   f"{ds.meta['n']:,}{'$^\\ast$' if capped else ''} & {ds.meta['d']} & {n_classes} & "
                   f"{spec.source} \\citep{{{spec.citation}}} \\\\".replace(",", "{,}", 1 if ds.meta["n"] >= 1000 else 0))
        md.append(f"| {DS_PRETTY[name]}{'†' if easy else ''} | {task} | {ds.meta['n']:,}{'\\*' if capped else ''} | "
                  f"{ds.meta['d']} | {'–' if n_classes == '--' else n_classes} | {spec.source} [@{spec.citation}] |")
    tex += [r"\bottomrule", r"\end{tabular}"]
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "datasets.tex").write_text("\n".join(tex) + "\n")
    (TAB / "datasets.md").write_text("\n".join(md) + "\n")


# ----------------------------------------------------------------------- main


def _set_outputs(cfg: dict):
    """Only the `full` config writes into paper/ and site/; others stay in their results dir."""
    global FIG_PDF, FIG_PNG, TAB, SITE_DATA, PAPER, VARS
    if cfg.get("name") == "full":
        PAPER = ROOT / "paper"
        VARS = ROOT / "_variables.yml"
        FIG_PDF, FIG_PNG, TAB, SITE_DATA = PAPER / "figures", ROOT / "site/assets/img", PAPER / "tables", ROOT / "site/data"
    else:
        base = Path(cfg.get("results_dir", "results")) / "report"
        PAPER = base
        VARS = base / "_variables.yml"
        FIG_PDF, FIG_PNG, TAB, SITE_DATA = base / "figures", base / "png", base / "tables", base / "site_data"


PAPER = ROOT / "paper"
VARS = ROOT / "_variables.yml"


def build_report(cfg: dict):
    style.apply()
    _set_outputs(cfg)
    results_dir = Path(cfg.get("results_dir", "results"))
    out: dict = {}
    bench = load_rows(results_dir, "benchmark")
    if bench:
        df = pd.DataFrame(bench)
        benchmark_tables(df, out)
        fig_benchmark(out["mean"], out["std"], out)
        fig_cd(out["mean"], out)
        fig_pareto(df, out["mean"], out)
        fig_attribution(df, out)
        tab = out["mean"].dropna()
        out["wilcoxon"] = stats.wilcoxon_vs(tab, "scf_local_l2")
        out["wilcoxon"].to_csv(results_dir / "wilcoxon_scf_local.csv", index=False)
        out["mean"].to_csv(results_dir / "benchmark_mean.csv")
        out["std"].to_csv(results_dir / "benchmark_std.csv")
        df.drop(columns=["attribution", "family_seconds"], errors="ignore").to_csv(results_dir / "benchmark_rows.csv", index=False)
    fig_toy(results_dir, load_rows(results_dir, "toy"), out)
    fig_ablation(load_rows(results_dir, "ablation"), out)
    fig_scaling(load_rows(results_dir, "scaling"), out, load_rows(results_dir, "ablation"))
    fig_label_eff(load_rows(results_dir, "label_efficiency"), out)
    fig_sparsity(load_rows(results_dir, "sparsity"), out)
    numbers_yml(out, results_dir)
    datasets_table()
    site_data(out, results_dir)
    summary = {}
    if "mean" in out:
        summary["benchmark_mean"] = {d: {m: (None if pd.isna(v) else round(float(v), 4)) for m, v in r.items()}
                                     for d, r in out["mean"].iterrows()}
        summary["ranks"] = {m: round(float(v), 3) for m, v in out["ranks"].items()}
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[cbc] report written: {len(list(FIG_PDF.glob('*.pdf')))} figures, tables in {TAB}")


def verify(cfg: dict, tol: float = 0.015) -> bool:
    """Compare a fresh run's summary with the committed reference within ``tol``."""
    results_dir = Path(cfg.get("results_dir", "results"))
    ref_p = ROOT / "configs" / "reference_summary.json"
    new = json.loads((results_dir / "summary.json").read_text())
    if not ref_p.exists():
        print("[cbc] no reference summary yet; nothing to verify")
        return True
    ref = json.loads(ref_p.read_text())
    bad = []
    for d, row in ref.get("benchmark_mean", {}).items():
        for m, v in row.items():
            w = new.get("benchmark_mean", {}).get(d, {}).get(m)
            if v is None or w is None:
                continue
            if abs(v - w) > tol:
                bad.append((d, m, v, w))
    for d, m, v, w in bad:
        print(f"[cbc] MISMATCH {d:15s} {m:14s} reference={v:.4f} now={w:.4f}")
    print(f"[cbc] verify: {'OK' if not bad else f'{len(bad)} mismatches'} (tolerance {tol})")
    return not bad
