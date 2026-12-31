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

from . import report_v6, stats, style
from .data import DATA_HOME, LARGE_N, REGISTRY, load, metric_of
from .methods import PRETTY, SVM_MAX_N
from .stack import DEFAULT_BANK as _BANK

BANK_KMAX = max(_BANK["kmeans"]["ks"])  # where the scaled bank sits on the granularity plots' k axis

ROOT = Path.cwd()
FIG_PDF = ROOT / "paper" / "figures"
FIG_PNG = ROOT / "site" / "assets" / "img"
TAB = ROOT / "paper" / "tables"
SITE_DATA = ROOT / "site" / "data"

MAIN_METHODS = ["rsc_local_l2", "rsc_l2", "scf_local_l2", "scf_raw_l2", "scf_l2", "scf_l1", "scf_svm", "linear_l2",
                "linear_l1", "kmeans_l2", "rff_l2", "nystrom_l2", "svm_rbf", "knn", "mlp", "realmlp", "tabm", "tabpfn",
                "tabicl", "rf", "hgb", "catboost", "kmtri_l2", "linear_pca_l2"]
# the paper's table shows these (every method is in the released CSVs and the HTML table)
PAPER_TABLE_METHODS = ["rsc_local_l2", "rsc_l2", "kmtri_l2", "scf_local_l2", "scf_l2", "linear_l2", "linear_pca_l2", "rff_l2",
                       "nystrom_l2", "svm_rbf",
                       "mlp", "realmlp", "tabm", "tabpfn", "tabicl", "rf", "hgb", "catboost"]
LINEAR_HEAD = {"rsc_local_l2", "rsc_l2", "scf_local_l2", "scf_raw_l2", "scf_l2", "scf_l1", "scf_svm", "linear_l2",
               "linear_l1", "kmeans_l2", "rff_l2", "nystrom_l2", "kmtri_l2", "linear_pca_l2"}
# method families for "which method wins where"
KIND = {"scf_local_l2": "stacked clusters", "scf_raw_l2": "stacked clusters", "scf_l2": "stacked clusters",
        "scf_l1": "stacked clusters", "scf_svm": "stacked clusters", "linear_l2": "linear", "linear_l1": "linear",
        "kmeans_l2": "single clustering", "rff_l2": "kernel", "svm_rbf": "kernel", "knn": "neighbours",
        "mlp": "neural network", "rf": "trees", "hgb": "trees",
        "rsc_l2": "random triangle codes", "rsc_local_l2": "random triangle codes", "nystrom_l2": "kernel",
        "kmtri_l2": "single clustering", "linear_pca_l2": "linear",
        "realmlp": "neural network", "tabm": "neural network", "tabpfn": "foundation model", "tabicl": "foundation model",
        "catboost": "trees"}
DS_PRETTY = {
    "iris": "Iris", "wine": "Wine", "breast_cancer": "Breast cancer", "digits": "Digits",
    "spirals": "Two spirals", "phoneme": "Phoneme", "letter": "Letter", "adult": "Adult",
    "higgs": "HIGGS", "covertype": "Covertype", "fashion_mnist": "Fashion-MNIST",
    "diabetes": "Diabetes", "friedman1": "Friedman-1", "kin8nm": "kin8nm",
    "california": "California", "superconduct": "Superconduct", "year": "MSD Year",
    "bank_marketing": "Bank marketing", "fremtpl": "Motor claims (freMTPL2)", "cas_reserving": "Loss reserving (CAS)",
    "polish_bankruptcy": "Polish bankruptcy", "taiwan_bankruptcy": "Taiwan bankruptcy",
    "credit_default": "Credit default", "audit_risk": "Audit risk", "dow_jones": "Dow Jones (next week)",
    "miniboone": "MiniBooNE", "diabetes130": "Hospital readmission", "airlines": "Airline delays",
    "black_friday": "Black Friday", "sgemm": "GPU kernel (SGEMM)",
}
DS_SHORT = {**{k: v for k, v in DS_PRETTY.items()}, "fremtpl": "Motor claims", "cas_reserving": "Loss reserving",
            "dow_jones": "Dow Jones", "diabetes130": "Readmission", "sgemm": "SGEMM"}
METRIC_TAG = {"auc": "AUC", "accuracy": "acc.", "r2": "$R^2$"}


def is_business(d: str) -> bool:
    return REGISTRY[d].domain == "business"


def blocks(names):
    """Datasets grouped as in every table and figure: science classification, science regression, business."""
    out = []
    for dom, task in style.DOMAIN_ORDER:
        sel = [d for d in dsorder(names) if REGISTRY[d].domain == dom and (task is None or REGISTRY[d].task == task)]
        if sel:
            out.append(((dom, task), sel))
    return out


# --------------------------------------------------------------------------- io


def load_rows(results_dir: Path, exp: str) -> list[dict]:
    rows = []
    for f in sorted(glob.glob(str(results_dir / "raw" / exp / "*.json"))):
        d = json.loads(Path(f).read_text())
        if d.get("status") == "ok":
            rows.extend(d["rows"])
    return rows


def save(fig, name: str, ax=None):
    """Write the figure, or only the panel ``ax`` of it. A figure saved panel by panel stays open for the next one."""
    FIG_PDF.mkdir(parents=True, exist_ok=True)
    FIG_PNG.mkdir(parents=True, exist_ok=True)
    crop = {} if ax is None else {"bbox_inches": ax.get_tightbbox().transformed(fig.dpi_scale_trans.inverted()).padded(0.05)}
    # Keep the PDFs reproducible: matplotlib otherwise stamps the current time, so every
    # `make report` dirties all 23 figures in git even when nothing but the timestamp changed.
    fig.savefig(FIG_PDF / f"{name}.pdf", metadata={"CreationDate": None}, **crop)
    fig.savefig(FIG_PDF / f"{name}.png", dpi=200, **crop)
    fig.savefig(FIG_PNG / f"{name}.png", dpi=200, **crop)
    if ax is None:
        plt.close(fig)


def dsorder(names):
    keys = list(REGISTRY)
    return sorted(names, key=lambda n: (REGISTRY[n].domain == "business", REGISTRY[n].task != "classification",
                                        REGISTRY[n].difficulty != "easy", keys.index(n)))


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
    tcols = [m for m in PAPER_TABLE_METHODS if m in methods]  # the PDF table; the HTML table shows every method
    tex = [r"\begin{tabular}{l" + "c" * len(tcols) + "}", r"\toprule",
           " & ".join([r"\textbf{Dataset}"] + [r"\rotatebox{70}{%s}" % PRETTY[m] for m in tcols]) + r" \\"]
    md = ["| Dataset | " + " | ".join(PRETTY[m] for m in methods) + " |", "|:--" + "|--:" * len(methods) + "|"]
    labels = {("science", "classification"): "Classification (accuracy)", ("science", "regression"): "Regression ($R^2$)",
              ("business", None): "Business and finance (metric in brackets)"}

    def cells(d, cols, bold, under, missing):
        best = mean.loc[d, cols].max()
        best_lin = mean.loc[d, [c for c in cols if c in LINEAR_HEAD]].max()
        out_cells = []
        for m in cols:
            v = mean.loc[d, m]
            if pd.isna(v):
                out_cells.append(missing)
                continue
            sv = f"{v:.3f}".replace("0.", ".", 1) if abs(v) < 1 else f"{v:.2f}"
            out_cells.append(bold(sv) if np.isclose(v, best) else under(sv) if m in LINEAR_HEAD and np.isclose(v, best_lin)
                             else sv)
        return out_cells

    for key, rows in blocks(order):
        label = labels[key]
        tex += [r"\midrule", r"\multicolumn{%d}{@{}l}{\emph{%s}} \\" % (len(tcols) + 1, label), r"\midrule"]
        md.append("| ***" + label + "*** |" + " |" * len(methods))
        prev = None
        for d in rows:
            diff = REGISTRY[d].difficulty
            if prev is not None and diff != prev:
                tex.append(r"\cmidrule(l){1-%d}" % (len(tcols) + 1))
            prev = diff
            easy = diff == "easy"
            tag = f" ({METRIC_TAG[metric_of(d)]})" if is_business(d) or metric_of(d) == "auc" else ""
            tc = cells(d, tcols, lambda v: r"\textbf{" + v + "}", lambda v: r"\underline{" + v + "}", "--")
            mc = cells(d, methods, lambda v: f"**{v}**", lambda v: f"[{v}]{{.underline}}", "–")
            tex.append(DS_SHORT[d] + tag + (r"$^\dagger$" if easy else "") + " & " + " & ".join(tc) + r" \\")
            md.append(f"| {DS_SHORT[d]}{tag}{'†' if easy else ''} | " + " | ".join(mc) + " |")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "benchmark.tex").write_text("\n".join(tex) + "\n")
    (TAB / "benchmark.md").write_text("\n".join(md) + "\n")


def v6_benchmark(df: pd.DataFrame, df_narrow: pd.DataFrame, out: dict, results_dir: Path = Path("results")):
    """The review round's evidence on the benchmark (report_v6): confirmatory family on the held-out sets and the
    rest of the inference, grid-edge rates, calibration, seed SDs, scaling controls, a CI for the gap closed."""
    mean_all = df.groupby(["dataset", "method"])["score"].mean().unstack()
    seeds = df.pivot_table(index=["dataset", "seed"], columns="method", values="score")
    alls = list(dsorder(mean_all.index))
    heldout = [d for d in alls if d not in report_v6.EXPLORATION]
    out["n_heldout"] = len(heldout)
    out["n_heldout_cls"] = sum(REGISTRY[d].task == "classification" for d in heldout)
    out["mean_all"] = mean_all
    out["exploration_pretty"] = [DS_PRETTY[d] for d in report_v6.EXPLORATION]
    pairs = [p for p in PLANNED_PAIRS]
    out["fam_ho"] = report_v6.planned_family(mean_all, seeds, pairs, heldout)
    out["fam_all"] = report_v6.planned_family(mean_all, seeds, pairs, alls)
    if len(df_narrow):
        nmean = df_narrow.groupby(["dataset", "method"])["score"].mean().unstack()
        out["fam_narrow"] = report_v6.planned_family(nmean, None, pairs, [d for d in heldout if d in nmean.index])
    out["fam_sens"] = report_v6.planned_family(mean_all, seeds, pairs,
                                               [d for d in heldout if d not in report_v6.SPLIT_SENSITIVE])
    if out["fam_ho"]:
        report_v6.planned_tables(out["fam_ho"], out["fam_all"], out.get("fam_narrow", {}), out["fam_sens"],
                                 PLANNED_WHAT, TAB)
    report_v6.scaling_table(mean_all, seeds, heldout, alls, TAB, out)
    archive = results_dir / "archive"
    report_v6.protocol_decomposition(df, df_narrow, pairs, TAB, out, archive / "v6_tol1e-4" / "benchmark")
    report_v6.convergence_audit(df[df.get("grid", pd.Series(index=df.index, dtype=object)) == "wide"], out,
                                archive / "v6_cap5000")
    out["edges"] = report_v6.edge_rates(df, df_narrow)
    report_v6.edges_table(out["edges"], TAB)
    out["calib"] = report_v6.calibration(df, TAB)
    report_v6.seed_sd_table(df, alls, TAB, DS_SHORT)
    if "gap" in out:  # a percentile bootstrap over datasets for the median gap closed
        rng = np.random.default_rng(0)
        ci = {}
        for m in out["gap"].columns:
            v = out["gap"][m].dropna().to_numpy()
            if len(v) >= 5:
                b = np.median(rng.choice(v, (2000, len(v))), axis=1)
                ci[m] = (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))
        out["gap_ci"] = ci


def gap_closure(mean: pd.DataFrame) -> pd.DataFrame:
    """(score - linear) / (best_tree - linear): share of the nonlinear gap a method closes."""
    ref = mean[["rf", "hgb"]].max(axis=1)
    lin = mean["linear_l2"]
    gap = (ref - lin).where((ref - lin) > 0.005)
    return mean.sub(lin, axis=0).div(gap, axis=0)


def fig_benchmark(mean: pd.DataFrame, std: pd.DataFrame, out: dict):
    gc = gap_closure(mean).dropna(how="all")
    order = [d for d in dsorder(gc.index)]
    show = [("linear_l2", "Linear L2"), ("rff_l2", "RFF + L2 (same width)"), ("nystrom_l2", "Nyström + L2"),
            ("svm_rbf", "RBF SVM"), ("mlp", "MLP"), ("scf_l2", "SCF + L2"), ("scf_local_l2", "SCF-local + L2"),
            ("rsc_local_l2", "RTC-local + L2"), ("hgb", "Gradient boosting")]
    show = [(m, lab) for m, lab in show if m in gc.columns]
    fig, ax = plt.subplots(figsize=(6.6, 0.26 * len(order) + 1.1))
    y = np.arange(len(order))[::-1]
    ax.axvline(0, color=style.AXIS, lw=1)
    ax.axvline(1, color=style.AXIS, lw=1, ls=(0, (2, 2)))
    colors = {"linear_l2": style.GRAY, "rff_l2": style.ORANGE, "scf_l2": "#84b9f3", "scf_local_l2": style.BLUE,
              "hgb": style.AQUA, "svm_rbf": style.YELLOW, "mlp": style.VIOLET, "nystrom_l2": style.ORANGE,
              "rsc_local_l2": style.MAGENTA}
    for m, lab in show:
        v = gc.loc[order, m].clip(-0.6, 1.25)
        ax.scatter(v, y, s=34 if m.startswith("scf") else 26, color=colors[m], marker=style.METHOD_MARKER[m],
                   label=lab, zorder=3, edgecolor="white", linewidth=0.8)
    for yi, d in zip(y, order):
        ax.plot([gc.loc[d, "scf_l2"], gc.loc[d, "scf_local_l2"]], [yi, yi], color="#cce3fd", lw=3, zorder=1)
    ax.set_yticks(y, [DS_SHORT[d] + (" (reg)" if REGISTRY[d].task == "regression" else "") for d in order])
    ax.set_xlabel("share of the linear-to-tree gap closed   (0 = linear L2,  1 = best of RF / GBDT)")
    ax.set_xlim(-0.65, 1.3)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=5, handletextpad=0.2, columnspacing=1.0)
    save(fig, "fig_benchmark")
    out["gap"] = gc
    out["gap_omitted"] = [d for d in dsorder(mean.index) if d not in gc.index]


PLANNED_PAIRS = (("rsc_l2", "kmtri_l2"), ("rsc_l2", "scf_l2"), ("rsc_local_l2", "scf_local_l2"), ("rsc_l2", "nystrom_l2"),
                 ("linear_pca_l2", "linear_l2"))


PLANNED_WHAT = {("rsc_l2", "kmtri_l2"): "random or $k$-means centres", ("rsc_l2", "scf_l2"): "centres and bank make-up",
                ("rsc_local_l2", "scf_local_l2"): "as above, with raw and gated terms",
                ("rsc_l2", "nystrom_l2"): "activation, whitening, landmarks, grid",
                ("linear_pca_l2", "linear_l2"): "the 64-d projection"}


def planned_table(rows, hp: dict, hs: dict):
    """The planned comparisons as a table (tex for the PDF float, md for HTML); numbers from `values`."""
    short = {"rsc_l2": "RTC", "kmtri_l2": "LTC", "scf_l2": "SCF", "rsc_local_l2": "RTC-local",
             "scf_local_l2": "SCF-local", "nystrom_l2": "Nyström", "linear_pca_l2": "Linear (PCA)", "linear_l2": "Linear"}
    tex = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
           r"Comparison & What differs & W/T/L & Diff. & Wilcoxon $p$ & Sign $p$ \\", r"\midrule"]
    md = ["| Comparison | What differs | W/T/L | Diff. | Wilcoxon $p$ | Sign $p$ |", "|:--|:--|:-:|:-:|:-:|:-:|"]
    for a, b, key, wl, diff in rows:
        name = f"{short[a]} vs {short[b]}"
        cells = [wl, diff, f"{hp[key]:.2g}", f"{hs[key]:.2g}"]
        tex.append(" & ".join([name, PLANNED_WHAT[(a, b)]] + cells) + r" \\")
        md.append("| " + " | ".join([name, PLANNED_WHAT[(a, b)]] + cells) + " |")
    tex += [r"\bottomrule", r"\end{tabular}"]
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "planned.tex").write_text("\n".join(tex) + "\n")
    (TAB / "planned.md").write_text("\n".join(md) + "\n")


def fig_planned(mean: pd.DataFrame, out: dict):
    """Per-dataset differences for the planned comparisons: the paired evidence behind tbl-planned."""
    pairs = [(a, b) for a, b in PLANNED_PAIRS if a in mean and b in mean]
    if not pairs:
        return
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(pairs) + 0.75))
    rng = np.random.default_rng(0)
    for i, (a, b) in enumerate(pairs):
        d = 100 * (mean[a] - mean[b]).dropna()
        y = len(pairs) - 1 - i
        held = np.array([n not in report_v6.EXPLORATION for n in d.index])
        for dom, c in (("science", style.VIOLET), ("business", style.AQUA)):
            here = np.array([REGISTRY[n].domain == dom for n in d.index])
            jit = rng.uniform(-0.17, 0.17, len(d))
            ax.scatter(d[here & held], y + jit[here & held], s=14, color=c, alpha=0.85, lw=0,
                       label={"science": "scientific", "business": "business"}[dom] if i == 0 else None, zorder=3)
            ax.scatter(d[here & ~held], y + jit[here & ~held], s=13, facecolor="none", edgecolor=c, lw=0.9, zorder=3)
        if i == 0:  # one neutral legend entry for the hollow marks, which keep their domain's colour
            ax.scatter([], [], s=13, facecolor="none", edgecolor=style.INK2, lw=0.9, label="exploration set")
        ax.plot([d[held].median()] * 2, [y - 0.3, y + 0.3], color=style.INK, lw=1.6, zorder=4,
                label="median, held-out sets" if i == 0 else None)
    ax.axvline(0, color=style.INK2, lw=0.8, zorder=1)
    ax.set_yticks(range(len(pairs)))
    ax.set_yticklabels([f"{PRETTY[a]} vs {PRETTY[b]}" for a, b in pairs][::-1])
    ax.set_xlabel("per-dataset difference in test score (×100); right of zero favours the first method")
    ax.legend(loc="lower right", fontsize=7, frameon=False, ncol=4, bbox_to_anchor=(1, 1.0))
    fig.tight_layout()
    save(fig, "fig_planned")


def fig_cd(mean: pd.DataFrame, out: dict):
    # a method missing on some dataset (TabPFN beyond 10 classes) is left out of the ranking rather than imputed
    methods = [m for m in MAIN_METHODS if m in mean.columns and mean[m].notna().all()]
    out["cd_excluded"] = [m for m in MAIN_METHODS if m in mean.columns and m not in methods]
    tab = mean[methods].dropna()
    ranks = stats.average_ranks(tab)
    k, n = len(methods), len(tab)
    cd = stats.nemenyi_cd(k, n)
    fr = stats.friedman(tab)
    out["ranks"], out["cd"], out["friedman"] = ranks, cd, fr
    lo, hi = 1, k
    half = (len(methods) + 1) // 2
    step = min(0.11, 0.66 / max(half, 1))
    fig, ax = plt.subplots(figsize=(6.6, 2.5 if half <= 7 else 3.4))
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
        yy = 0.72 - step * (i if left else len(items) - 1 - i)
        xx = lo - 0.25 if left else hi + 0.25
        c = style.METHOD_COLOR.get(m, style.GRAY)
        c = c if c != style.GRAY else style.INK2
        ax.plot([r, r, xx], [0.82, yy, yy], color=c, lw=1)
        name = PRETTY[m] + ("†" if m in report_v6.DEFAULT_PROTOCOL else "")
        ax.text(xx + (-0.05 if left else 0.05), yy, f"{name}  {r:.2f}" if left else f"{r:.2f}  {name}",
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
            f"Nemenyi $\\alpha$ = 0.05;  † published defaults, all others tuned on the inner split",
            fontsize=7, color=style.INK2)
    save(fig, "fig_cd")


def fig_pareto(df: pd.DataFrame, mean: pd.DataFrame, out: dict):
    big = [d for d in mean.index if REGISTRY[d].difficulty == "hard"]
    sub = df[df.dataset.isin(big)]
    # in-context learners (TabPFN, TabICL) do their work when they predict, so their fit time alone is near zero
    pred = sub["predict_seconds"].fillna(0) if "predict_seconds" in sub else 0
    sec = sub["fit_seconds"].where(~sub.method.isin(["tabpfn", "tabicl"]), sub["fit_seconds"] + pred)
    t = sec.groupby(sub.method).median()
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
    ax.set_xlabel("median fit time incl. model selection [s] (hard datasets;\nfor TabPFN and TabICL, fit + predict)")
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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 0.17 * len(fam) + 1.0), gridspec_kw={"width_ratios": [9, 4]})
    cm = style.sequential_cmap()
    for ax, M, title in ((ax1, fam, "share of |coef| mass by clustering family"),
                         (ax2, gran, "…by granularity")):
        im = ax.imshow(M.to_numpy(), cmap=cm, vmin=0, vmax=max(0.35, M.to_numpy().max()), aspect="auto")
        ax.set_xticks(range(M.shape[1]), list(M.columns), rotation=40, ha="right")
        ax.set_yticks(range(M.shape[0]), [DS_SHORT[d] for d in M.index] if ax is ax1 else [])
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
    ax.set_xticks(range(len(cols)), [c.replace("soft-only", "graded-only").replace("kmeans-tri", "triangle k-means").replace("only:", "only ")
                                       .replace("drop:", "drop ") for c in cols],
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
                ax.text(step.index[0] * 0.9, step.iloc[0], "+ triangle k-means ", ha="right", va="bottom",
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


def fig_hero(results_dir: Path, rows):
    """The site's above-the-fold figure: one linear model on three descriptions of the two spirals.

    Three panels rather than the 4 x 5 grid of ``fig_toy``: at hero size the full grid is unreadable. Raw inputs /
    many clusterings / random centres tells the site's story ("clustering features, without the clustering") in one
    glance. Arrays from before the toy experiment had an RTC arm fall back to raw / one clustering / stacked codes.
    """
    path = results_dir / "arrays" / "toy_spirals.npz"
    if not path.exists():
        return
    z = np.load(path)
    n = z["gx"].shape[0]
    acc = pd.DataFrame(rows).set_index(["toy", "method"])["accuracy"] if rows else None
    if "p_rtc" in z:
        cols = [("p_linear", "Raw inputs", "linear_l2"), ("p_scf", "Many clusterings", "scf_l2"),
                ("p_rtc", "Random centres", "rsc_l2")]
    else:
        cols = [("p_linear", "Raw inputs", "linear_l2"), ("p_kmeans32", "One clustering", "kmeans32_l2"),
                ("p_scf", "Stacked codes", "scf_l2")]
    edge = style.METHOD_COLOR.get(cols[-1][2], style.BLUE)
    fig, axes = plt.subplots(1, len(cols), figsize=(6.3, 2.6))
    cm = style.diverging_cmap()
    sub = np.random.default_rng(0).choice(len(z["ytr"]), 420, replace=False)
    for j, (key, title, mkey) in enumerate(cols):
        ax = axes[j]
        P = z[key].reshape(n, n)
        ax.contourf(z["gx"], z["gy"], P, levels=np.linspace(0, 1, 11), cmap=cm, alpha=0.9)
        ax.contour(z["gx"], z["gy"], P, levels=[0.5], colors=style.INK, linewidths=0.8)
        ax.scatter(z["Xtr"][sub, 0], z["Xtr"][sub, 1], c=np.where(z["ytr"][sub] == 1, style.BLUE, style.RED),
                   s=4.5, lw=0, alpha=0.85)
        a = float(acc.get(("spirals", mkey), np.nan)) if acc is not None else np.nan
        ax.set_title(title, fontsize=14, color=style.INK, pad=5)
        ax.text(0.04, 0.05, "–" if np.isnan(a) else f"{100 * a:.1f}% held-out", transform=ax.transAxes,
                fontsize=13.5, color=style.INK, bbox=dict(fc="white", ec="none", alpha=0.82, pad=1.6))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(j == len(cols) - 1)
            sp.set_color(edge)
            sp.set_linewidth(2.0)
    fig.tight_layout(pad=0.25, w_pad=0.45)
    save(fig, "fig_hero")


# ----------------------------------------------------------------- v2 analyses


def fig_winners(mean: pd.DataFrame, out: dict):
    """Which method works where: per-dataset rank of every method, grouped by kind of data."""
    methods = [m for m in MAIN_METHODS if m in mean.columns]
    M = mean[methods]
    R = M.rank(axis=1, ascending=False, method="min")
    groups = blocks(M.index)
    order = [d for _, ds in groups for d in ds]
    R, M = R.loc[order], M.loc[order]
    fig, ax = plt.subplots(figsize=(6.9, 0.19 * len(order) + 1.25))
    cm = matplotlib.colors.LinearSegmentedColormap.from_list("rank", style.SEQ[::-1] + ["#ffffff"])
    ax.imshow(R.to_numpy(), cmap=cm, vmin=1, vmax=len(methods), aspect="auto")
    for i, d in enumerate(order):
        for j in range(len(methods)):
            r = R.iat[i, j]
            if not np.isfinite(r):
                ax.text(j, i, "–", ha="center", va="center", fontsize=5.6, color=style.AXIS)
                continue
            rgb = cm((r - 1) / max(1, len(methods) - 1))[:3]
            dark = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] < 0.45  # text colour from cell luminance
            ax.text(j, i, f"{int(r)}", ha="center", va="center", fontsize=5.6,
                    color="white" if dark else style.INK, fontweight="bold" if r == 1 else "normal")
        if M.loc[d].notna().any():
            ax.text(len(methods) - 0.3, i, PRETTY[M.loc[d].idxmax()], ha="left", va="center", fontsize=6,
                    color=style.INK)
    y = -0.5
    for _, ds in groups:
        if y > -0.5:
            ax.axhline(y, color="white", lw=2.5)
        y += len(ds)
    ax.set_xticks(range(len(methods)), [PRETTY[m] for m in methods], rotation=50, ha="right")
    ax.set_yticks(range(len(order)), [DS_SHORT[d] + (f" ({METRIC_TAG[metric_of(d)]})".replace("$", "")
                                                      .replace("R^2", "R²") if is_business(d) else "")
                                      for d in order])
    ax.grid(False)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    ax.set_title("rank on each dataset (1 = best)                       winner", loc="right", fontsize=7, fontweight="normal",
                 color=style.INK2)
    save(fig, "fig_winners")
    win = M[M.notna().any(axis=1)].idxmax(axis=1)  # a dataset with no finite score has no winner
    out["winners"] = win
    out["ranks_by_dataset"] = R
    kinds = win.map(KIND)
    out["winner_kind"] = kinds


def _delta_heat(ax, D: pd.DataFrame, cols, title, lim=None):
    lim = lim or max(0.02, np.nanpercentile(np.abs(D.to_numpy()), 95))
    im = ax.imshow(D[cols].to_numpy(), cmap=style.diverging_cmap(), vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(D)), [DS_SHORT[d] for d in D.index])
    ax.grid(False)
    ax.set_title(title, loc="left")
    for i in range(D.shape[0]):
        for j, c in enumerate(cols):
            v = D[c].iat[i]
            if np.isfinite(v):
                ax.text(j, i, f"{100 * v:+.1f}".replace("+0.0", "0").replace("-0.0", "0"), ha="center", va="center",
                        fontsize=5.8, color="white" if abs(v) > 0.6 * lim else style.INK)
    return im


COMB_COLS = ["stack", "consensus", "consensus-ladder", "crossed", "stack+crossed", "stack+consensus"]
RAND_COLS = ["random-voronoi", "random-trees", "random-tri", "kmeans-tri", "scf"]


def fig_combine_random(comb_rows, rand_rows, out: dict):
    if not comb_rows and not rand_rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.75), gridspec_kw={"width_ratios": [6, 5]})
    if comb_rows:
        c = pd.DataFrame(comb_rows).groupby(["dataset", "variant"])["score"].mean().unstack()
        c = c.loc[dsorder(c.index)]
        Dc = c.sub(c["stack-hard"], axis=0)
        _delta_heat(axes[0], Dc, [x for x in COMB_COLS if x in Dc], "combining: Δ vs stacked hard partitions (×100)")
        out["combine"], out["combine_raw"] = Dc, c
    if rand_rows:
        r = pd.DataFrame(rand_rows)
        banks = r[r["M"].isna()].groupby(["dataset", "bank"])["score"].mean().unstack()
        banks = banks.loc[dsorder(banks.index)]
        Dr = banks.sub(banks["kmeans"], axis=0)
        _delta_heat(axes[1], Dr, [x for x in RAND_COLS if x in Dr], "random partitions: Δ vs learned k-means (×100)")
        if comb_rows:  # the left panel already names the datasets
            axes[1].set_yticks(range(len(Dr)), [])
        out["random"], out["random_raw"] = Dr, banks
        curves = r[r["M"].notna()].copy()
        curves["family"] = curves["bank"].str.split("@").str[0]
        out["random_curves"] = curves.groupby(["dataset", "family", "M"])["score"].mean()
    for ax, rows in ((axes[0], comb_rows), (axes[1], rand_rows)):
        ax.set_visible(bool(rows))  # one experiment alone: no empty panel
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_combine_random")


# ------------------------------------------------------------------------- v3: knobs and extensions
EXT_COLS = ["scf+marginal", "scf+subspace", "extended", "extended+raw", "marginal", "raw+marginal"]
EXT_PRETTY = {"scf": "SCF", "scf+marginal": "+ bins", "scf+subspace": "+ triples", "extended": "+ both",
              "extended+raw": "+ both + raw", "marginal": "bins only", "raw+marginal": "raw + bins"}
BAL_METRICS = ["score", "balanced_accuracy", "minority_recall", "minority_f1", "log_loss"]


def _selected(df: pd.DataFrame, by: str) -> pd.Series:
    """Per (dataset, seed): the test score of the setting with the best inner-validation score; mean over seeds."""
    pick = df.loc[df.groupby(["dataset", "seed"])["val_score"].idxmax()]
    return pick.groupby("dataset")["score"].mean()


def v3_results(results_dir: Path, out: dict):
    """Aggregate the granularity, extensions and balance experiments (each optional)."""
    g = load_rows(results_dir, "granularity")
    if g:
        G = pd.DataFrame(g)
        km, sc = G[G["method"] == "kmeans_k"], G[G["method"] == "scf_scale"]
        out["gran_km"] = km.groupby(["dataset", "k"])["score"].mean().unstack()
        out["gran_scale"] = sc.groupby(["dataset", "scale"])["score"].mean().unstack()
        out["gran_km_sel"], out["gran_scale_sel"] = _selected(km, "k"), _selected(sc, "scale")
        if "n_features" in sc:
            out["gran_cols"] = sc.groupby("scale")["n_features"].median()
        out["gran_scale_pick"] = sc.loc[sc.groupby(["dataset", "seed"])["val_score"].idxmax()].groupby("dataset")["scale"]\
            .agg(lambda s: s.value_counts().index[0])
        out["gran_km_pick"] = km.loc[km.groupby(["dataset", "seed"])["val_score"].idxmax()].groupby("dataset")["k"]\
            .agg(lambda s: s.value_counts().index[0])
        fig_granularity(out)
    e = load_rows(results_dir, "extensions")
    if e:
        E = pd.DataFrame(e).groupby(["dataset", "variant"])["score"].mean().unstack()
        E = E.loc[dsorder(E.index)]
        out["ext_raw"], out["ext"] = E, E.sub(E["scf"], axis=0)
        fig_extensions(out)
    b = load_rows(results_dir, "balance")
    if b:
        B = pd.DataFrame(b)
        out["balance"] = B.groupby(["dataset", "method", "weight"])[[m for m in BAL_METRICS if m in B]].mean()
        out["balance_share"] = B.groupby("dataset")["minority_share"].first()


def fig_granularity(out: dict):
    km, sc = out["gran_km"], out["gran_scale"]
    names = dsorder(km.index)
    cols = 4
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.9, 1.55 * rows + 0.35), squeeze=False)
    for ax, d in zip(axes.ravel(), names):
        k = km.loc[d].dropna()
        ax.plot(k.index, k.values, color=style.GRAY, marker="v", ms=3, lw=1.2, label="one k-means")
        if d in sc.index:
            s = sc.loc[d].dropna()
            ax.plot(BANK_KMAX * s.index.to_numpy(), s.values, color=style.BLUE, marker="o", ms=3.5, lw=1.6,
                    label="bank, k scaled")
            ax.scatter([BANK_KMAX], [s.get(1.0, np.nan)], s=36, facecolor="white", edgecolor=style.BLUE, zorder=5, lw=1.5)
        ax.set_xscale("log", base=2)
        ax.set_title(f"{DS_SHORT[d]} ({METRIC_TAG[metric_of(d)]})", loc="left", fontsize=7.5)
        ax.tick_params(labelsize=6)
        ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=4))
    for ax in axes.ravel()[len(names):]:
        ax.set_visible(False)
    axes[0, 0].legend(fontsize=6, frameon=False, loc="lower right")
    fig.supxlabel("cells: k of one k-means, or the bank's largest k (open circle: SCF as benchmarked)", fontsize=7)
    fig.tight_layout(h_pad=0.6, w_pad=0.5)
    save(fig, "fig_granularity")


def fig_extensions(out: dict):
    D = out["ext"]
    cols = [c for c in EXT_COLS if c in D]
    fig, ax = plt.subplots(figsize=(3.3, 0.16 * len(D) + 1.1))
    P = D[cols].rename(columns=EXT_PRETTY)
    _delta_heat(ax, P, list(P.columns), "Δ vs SCF + L2 (×100)", lim=0.05)
    fig.tight_layout()
    save(fig, "fig_extensions")


def v3_numbers(out: dict, cmd, pct):
    def sc(d, v):
        return pct(v) if REGISTRY[d].task == "classification" else f"{v:.3f}"

    if "gran_km" in out:
        km, s = out["gran_km"], out["gran_scale"]
        best_k = km.max(axis=1)
        base = s[1.0] if 1.0 in s else None
        cmd("NGranDatasets", len(km))
        cmd("GranKs", ", ".join(str(int(k)) for k in km.columns))
        cmd("GranScales", ", ".join(f"{x:g}" for x in s.columns))
        if base is not None:
            both = best_k.index.intersection(base.index)
            cmd("NGranStackBeatsBestK", int((base[both] > best_k[both] + 0.001).sum()))
            cmd("GranStackOverBestK", f"{100 * (base[both] - best_k[both]).mean():.1f}")
            cmd("GranStackOverBestKMedian", f"{100 * (base[both] - best_k[both]).median():.1f}")
            if 0.5 in s:
                cmd("NGranHalfBeatsBestK", int((s[0.5][both] > best_k[both] + 0.001).sum()))
            if "gran_cols" in out:
                cmd("GranBankCols", f"{int(round(out['gran_cols'].get(1.0, 0), -2)):,}")
                if 0.5 in out["gran_cols"]:
                    cmd("GranHalfBankCols", f"{int(round(out['gran_cols'][0.5], -2)):,}")
            sel = out["gran_scale_sel"].reindex(both)
            cmd("GranScaleSelDelta", f"{100 * (sel - base[both]).mean():+.1f}")
            cmd("NGranScaleSelBetter", int((sel > base[both] + 0.001).sum()))
            cmd("NGranScaleSelWorse", int((sel < base[both] - 0.001).sum()))
            best_s = s.idxmax(axis=1)
            cmd("NGranBestScaleOne", int((best_s == 1.0).sum()))
            cmd("NGranBestScaleFiner", int((best_s > 1.0).sum()))
            cmd("NGranBestScaleCoarser", int((best_s < 1.0).sum()))
        kmax = km.apply(lambda r: r.dropna().index.max(), axis=1)
        cmd("NGranBestKLargest", int((km.idxmax(axis=1) == kmax).sum()))
        cmd("GranKmSelGap", f"{100 * (out['gran_km_sel'] - best_k).mean():+.1f}")
        for d in km.index:
            cmd(f"GranBestK{mk(d)}", int(km.loc[d].idxmax()))
            cmd(f"GranBestKScore{mk(d)}", sc(d, km.loc[d].max()))
            if base is not None and d in base:
                cmd(f"GranScf{mk(d)}", sc(d, base[d]))
    if "ext" in out:
        D, raw = out["ext"], out["ext_raw"]
        cmd("NExtDatasets", len(D))
        for c in D.columns:
            if c == "scf":
                continue
            cmd("Ext" + mk(c.replace("+", "_")), f"{100 * D[c].mean():+.1f}")
            cmd("ExtMedian" + mk(c.replace("+", "_")), f"{100 * D[c].median():+.1f}")
            cmd("ExtWins" + mk(c.replace("+", "_")), int((D[c] > 0.001).sum()))
            cmd("ExtLosses" + mk(c.replace("+", "_")), int((D[c] < -0.001).sum()))
        for d in raw.index:
            for c in ("scf", "extended", "extended+raw", "marginal"):
                if c in raw and pd.notna(raw.loc[d, c]):
                    cmd(f"ExtRaw{mk(c.replace('+', '_'))}{mk(d)}", sc(d, raw.loc[d, c]))
        if "mean" in out:
            # columns may be missing (e.g. the benchmark's `extra` part not run): guard every one
            m = out["mean"].reindex(index=raw.index, columns=["rf", "hgb", "linear_l2", "scf_local_l2", "rff_l2", "mlp"])
            best = raw["extended+raw"] if "extended+raw" in raw else None
            if best is not None:
                tree = m[["rf", "hgb"]].max(axis=1)
                gap = (best - m["linear_l2"]) / (tree - m["linear_l2"])
                ok = ((tree - m["linear_l2"]).abs() > 0.005) & gap.notna()
                if ok.any():
                    cmd("GapExtendedRaw", pct(gap[ok].median()))
                for name, col in (("Local", "scf_local_l2"), ("Hgb", "hgb"), ("Rff", "rff_l2"), ("Mlp", "mlp")):
                    if m[col].notna().any():
                        cmd(f"NExtRawBeats{name}", int((best > m[col] + 0.001).sum()))
    if "balance" in out:
        Bm = out["balance"]
        ds = Bm.index.get_level_values(0).unique()
        cmd("NBalDatasets", len(ds))
        n_kind: dict[str, int] = {}
        for meth in Bm.index.get_level_values(1).unique():
            for met in BAL_METRICS:
                if met not in Bm:
                    continue
                try:
                    a = Bm.xs((meth, "balanced"), level=(1, 2))[met]
                    n = Bm.xs((meth, "none"), level=(1, 2))[met]
                except KeyError:
                    continue
                dlt = (a - n).dropna()
                cmd(f"Bal{mk(meth)}{mk(met)}", f"{100 * dlt.mean():+.1f}" if met != "log_loss" else f"{dlt.mean():+.3f}")
                cmd(f"BalWins{mk(meth)}{mk(met)}", int((dlt > 0.001).sum()))
                if met == "score":
                    kinds = pd.Series({d: metric_of(d) for d in dlt.index})
                    for kind, tag in (("auc", "Auc"), ("accuracy", "Acc")):
                        sub = dlt[kinds[kinds == kind].index]
                        if len(sub):
                            cmd(f"Bal{mk(meth)}{tag}", f"{100 * sub.mean():+.1f}")
                            n_kind[tag] = len(sub)

        for tag, n in n_kind.items():
            cmd(f"NBal{tag}", n)


def v3_site(out: dict, payload: dict, results_dir: Path):
    nn = lambda v: None if pd.isna(v) else round(float(v), 4)  # noqa: E731
    if "gran_km" in out:
        km, s = out["gran_km"], out["gran_scale"]
        payload["granularity_kmax"] = BANK_KMAX
        payload["granularity"] = {d: {"kmeans": [[int(k), nn(v)] for k, v in km.loc[d].dropna().items()],
                                      "scale": [[float(x), nn(v)] for x, v in s.loc[d].dropna().items()] if d in s.index else [],
                                      "kmeans_sel": nn(out["gran_km_sel"].get(d)), "scale_sel": nn(out["gran_scale_sel"].get(d)),
                                      "kmeans_pick": int(out["gran_km_pick"].get(d)),
                                      "scale_pick": float(out["gran_scale_pick"].get(d, 1.0))} for d in dsorder(km.index)}
        if "gran_cols" in out:
            payload["granularity_cols"] = {f"{x:g}": int(v) for x, v in out["gran_cols"].items()}
    if "ext" in out:
        raw = out["ext_raw"]
        payload["extensions"] = {"cols": ["scf"] + [c for c in EXT_COLS if c in raw], "names": EXT_PRETTY,
                                 "rows": {d: {c: nn(raw.loc[d, c]) for c in raw.columns} for d in raw.index}}
    if "balance" in out:
        Bm = out["balance"].reset_index()
        payload["balance"] = {"metrics": [m for m in BAL_METRICS if m in Bm],
                              "share": {d: round(float(v), 4) for d, v in out["balance_share"].items()},
                              "rows": [{k: (nn(v) if isinstance(v, float) else v) for k, v in r.items()}
                                       for r in Bm.to_dict("records")]}
    p = results_dir / "arrays" / "illus_kernel_check.npz"
    if p.exists():
        z = np.load(p)
        payload["kernel_check"] = {"max_abs_diff": float(z["max_abs_diff"]), "pred_scale": float(z["pred_scale"]),
                                   "n_partitions": int(z["n_partitions"]), "n_cols": int(z["n_cols"]),
                                   "K_example": z["K_example"].astype(int).tolist(), "n_train": int(z["n_train"]),
                                   "n_test": int(z["n_test"]), "acc": float(z["acc"])}


# ------------------------------------------------------------------------- v4: random triangle codes
MECH_MS = [1, 2, 4, 8]


def v4_results(results_dir: Path, out: dict):
    """Aggregate the soft_random (mechanism) and multitask experiments (each optional)."""
    r = load_rows(results_dir, "soft_random")
    if r:
        R = report_v6._complete(pd.DataFrame([x for x in r if x.get("variant") != "_diagnostics"]))
        out["mech"] = R.groupby(["dataset", "variant"])["score"].mean().unstack()
        done = set(R.dataset)  # the diagnostics cover the same datasets as the scores
        diags = [x for x in r if x.get("variant") == "_diagnostics" and x["dataset"] in done]
        rows = []
        for x in diags:
            for fam, dd in x["diagnostics"].items():
                for m in MECH_MS:
                    rows.append({"dataset": x["dataset"], "seed": x["seed"], "family": fam, "M": m,
                                 "rank99": dd["rank99"][str(m)], "entropy_rank": dd["entropy_rank"][str(m)],
                                 "target_alignment": dd["target_alignment"][str(m)], "rho": dd["rho"],
                                 "novelty": dd.get("novelty")})
        out["mech_diag"] = pd.DataFrame(rows)
    lm = load_rows(results_dir, "landmarks")
    if lm:  # v6: the exploration sets (out["lm"]) and the held-out check (out["lm_ho"]) are kept apart
        report_v6.landmarks_v6(lm, TAB, out)
        if "lm" in out and len(out["lm"]):
            landmarks_table(out["lm"])
    a = load_rows(results_dir, "soft_activation")
    if a:
        A = pd.DataFrame(a)
        out["act"] = A.groupby(["dataset", "variant"])["score"].mean().unstack()
        # fits that chose the weakest penalty on offer: a large C (classification) or a small alpha (ridge)
        weak = np.where(A["task"] == "classification", A["grid_edge"] == "high", A["grid_edge"] == "low")
        out["act_weak"] = pd.Series(weak, index=A.index).groupby(A["variant"]).agg(["sum", "size"])
    t = load_rows(results_dir, "tri_threshold")
    if t:  # post hoc (E18): the triangle code's threshold, mean distance (RTC) against median distance
        T = report_v6._complete(pd.DataFrame(t))
        out["trithr"] = T.groupby(["dataset", "variant"])["score"].mean().unstack()
        out["trithr_share"] = T.groupby(["dataset", "variant"])["active_share"].mean().unstack()
    if "mech" in out:
        fig_mechanism(out)
    report_v6.budget_study(load_rows(results_dir, "budget"), out)  # post hoc (E21), shown in the next table
    report_v6.restarts_study(load_rows(results_dir, "restarts"), out, TAB)  # post hoc (E19)
    report_v6.ablation_wide(load_rows(results_dir, "ablation_wide"), out)
    report_v6.studies_table(lambda exp: load_rows(results_dir, exp), out, TAB)
    m = load_rows(results_dir, "multitask")
    if m:
        T = pd.DataFrame(m)
        out["mt"] = T.groupby(["dataset", "method"])[["mean_auc", "seconds"]].mean()
        out["mt_tasks"] = T.groupby("dataset")["n_tasks"].first()
        fig_multitask(out)


def _mech_delta(out):
    """Points (x100) relative to one learned draw, per dataset."""
    M = out["mech"]
    return M.sub(M["learned@1"], axis=0) * 100


def _tci(x: pd.Series) -> float:
    """Half-width of a 95% t-interval for the mean over datasets."""
    from scipy.stats import t as _t

    x = x.dropna()
    return float(_t.ppf(0.975, len(x) - 1) * x.std() / np.sqrt(len(x))) if len(x) > 1 else 0.0


def fig_mechanism(out: dict):
    """Four panels, 2 x 2 so the labels stay legible at column width; error bars are 95% t-intervals over datasets."""
    D, G = _mech_delta(out), out["mech_diag"]
    act = "act" in out
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0))
    axes = axes.ravel()
    fs = 8
    ax = axes[0]
    for fam, c, mk_, lab, dx in (("learned", style.BLUE, "o", "k-means restarts", -0.04),
                                 ("random", style.MAGENTA, "s", "random draws", 0.04)):
        ms_ = [m for m in MECH_MS if f"{fam}@{m}" in D]
        cols = [f"{fam}@{m}" for m in ms_]
        ax.errorbar(np.array(ms_) * 2 ** dx, D[cols].mean().to_numpy(), yerr=[_tci(D[c]) for c in cols], color=c,
                    marker=mk_, lw=1.6, ms=5, capsize=2, label=lab)
    for v, c, mk_, lab, dx in (("bagged@4", style.BLUE, "^", "bagged k-means (M = 4)", -0.12),
                               ("kpp@4", style.GRAY, "v", "k-means++ seeds (M = 4)", 0.12),
                               ("rbf@4", style.ORANGE, "D", "random, Gaussian (M = 4)", 0.2)):
        if v in D:
            ax.errorbar([4 * 2 ** dx], [D[v].mean()], yerr=[_tci(D[v])], color=c, marker=mk_, ms=5, capsize=2, lw=0,
                        elinewidth=1, zorder=4, label=lab, mec="white", mew=0.6)
    ax.axhline(0, color=style.AXIS, lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(MECH_MS, [str(m) for m in MECH_MS])
    ax.set_xlabel("centre sets per k (M)", fontsize=fs)
    ax.set_ylabel("vs one k-means set (×100)", fontsize=fs)
    ax.set_title("a · more draws", loc="left", fontsize=fs + 1)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.5 * (hi - lo))  # headroom, so the five legend entries sit above the error bars
    ax.legend(fontsize=6.8, frameon=False, loc="upper left")
    ax = axes[1]
    ks = [k for k in (8, 32, 128, 512) if f"random-k={k}" in D]
    ax.errorbar(ks, [D[f"random-k={k}"].mean() for k in ks], yerr=[_tci(D[f"random-k={k}"]) for k in ks],
                color=style.MAGENTA, marker="s", lw=1.6, ms=5, capsize=2, label="random centres")
    lk = sorted(int(c.split("=")[1]) for c in D.columns if c.startswith("learned-k="))
    # no joining line: k-means was run at two values of k only
    ax.errorbar(lk, [D[f"learned-k={k}"].mean() for k in lk], yerr=[_tci(D[f"learned-k={k}"]) for k in lk],
                color=style.BLUE, marker="o", lw=0, elinewidth=1.6, ms=5, capsize=2, label="k-means centres")
    ax.axhline(0, color=style.AXIS, lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks([8, 32, 128, 512], ["8", "32", "128", "512"])
    ax.set_xlabel("k (centres per set); about 2,720 centres in all", fontsize=fs)
    ax.set_ylabel("vs one k-means set (×100)", fontsize=fs)
    ax.set_title("b · the same centres, split by k", loc="left", fontsize=fs + 1)
    ax.legend(fontsize=6.8, frameon=False)
    ax = axes[2]
    # one thin line per dataset and the median: HIGGS has several times the directions of the others, so a mean misleads
    for fam, c, mk_, lab in (("learned", style.BLUE, "o", "k-means restarts"), ("random", style.MAGENTA, "s", "random draws")):
        g = G[G.family == fam].groupby(["dataset", "M"])["rank99"].mean().unstack()
        for _, r in g.iterrows():
            ax.plot(g.columns, r.to_numpy(), color=c, lw=0.7, alpha=0.35)
        ax.plot(g.columns, g.median().to_numpy(), color=c, marker=mk_, lw=1.8, ms=5, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_yticks([20, 50, 100, 200, 400], ["20", "50", "100", "200", "400"])
    ax.minorticks_off()
    ax.set_xticks(MECH_MS, [str(m) for m in MECH_MS])
    ax.set_xlabel("centre sets per k (M)", fontsize=fs)
    ax.set_ylabel("directions holding 99% of variance", fontsize=fs)
    ax.set_title("c · new code directions (median, datasets)", loc="left", fontsize=fs + 1)
    ax.legend(fontsize=6.8, frameon=False, loc="upper left")
    ax = axes[3]
    if act:
        Ad = out["act"].sub(out["act"]["triangle"], axis=0) * 100
        order = [v for v in ACT_VARIANTS if v in Ad]
        y = np.arange(len(order))[::-1]
        ax.axvline(0, color=style.AXIS, lw=1)
        for yi, v in zip(y, order):
            ax.scatter(Ad[v], [yi] * len(Ad), color=ACT_COLOR[v], s=16, alpha=0.5, lw=0)
            ax.errorbar([Ad[v].mean()], [yi], xerr=[_tci(Ad[v])], color=ACT_COLOR[v], marker="D", ms=6, capsize=2,
                        mec="white", mew=0.8, zorder=3)
        ax.set_yticks(y, [ACT_LABEL[v] for v in order], fontsize=fs)
        ax.set_xlabel("vs the triangle code on the same random centres (×100)", fontsize=fs)
        ax.set_title("d · which graded code (dots: datasets)", loc="left", fontsize=fs + 1)
        ax.grid(axis="y", visible=False)
    else:
        ax.axis("off")
    for ax in axes:
        ax.tick_params(labelsize=fs - 0.5)
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    save(fig, "fig_mechanism")


ACT_VARIANTS = ["triangle", "triangle-norm", "gaussian", "softmax"]
ACT_LABEL = {"triangle": "triangle", "triangle-norm": "triangle, sum 1", "gaussian": "Gaussian", "softmax": "softmax"}
ACT_COLOR = {"triangle": style.MAGENTA, "triangle-norm": "#f5a3c7", "gaussian": style.ORANGE, "softmax": "#ffc48a"}


MT_METHODS = [("rsc_shared", "RTC, shared ridge", style.MAGENTA, "o"), ("scf_shared", "SCF, shared ridge", style.BLUE, "o"),
              ("rsc_logistic", "RTC, logistic per task", style.MAGENTA, "s"),
              ("linear_shared", "Linear, shared ridge", style.GRAY, "x"), ("hgb", "Grad. boosting per task", style.AQUA, "^"),
              ("catboost", "CatBoost per task", style.AQUA, "v"),
              ("rff_shared", "RFF, shared ridge", style.ORANGE, "s"), ("nystrom_shared", "Nyström, shared ridge", style.ORANGE, "d")]


def fig_multitask(out: dict):
    mt = out["mt"]
    names = dsorder(mt.index.get_level_values(0).unique())
    fig, axes = plt.subplots(1, len(names), figsize=(6.9, 2.0), squeeze=False)
    for ax, d in zip(axes[0], names):
        sub = mt.loc[d]
        for m, lab, c, mk_ in MT_METHODS:
            if m in sub.index:
                kw = {} if mk_ == "x" else {"edgecolor": "white", "lw": 0.6}
                ax.scatter(sub.loc[m, "seconds"], sub.loc[m, "mean_auc"], color=c, marker=mk_, s=30, label=lab, zorder=3,
                           **kw)
        ax.set_xscale("log")
        ax.set_title(f"{DS_SHORT[d]} ({int(out['mt_tasks'][d])} tasks)", loc="left", fontsize=7.5)
        ax.set_xlabel("total seconds, all tasks")
    axes[0, 0].set_ylabel("mean AUC over tasks")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "fig_multitask")


LM_CENTRES = (("random", "random training points ($q$)"), ("learned", "$k$-means centres"),
              ("akm", "$q^{d/(d+2)}$ (limiting law)"), ("a05", "$q^{1/2}$"), ("a0", "$q^{0}$ (flat on the support)"),
              ("a2", "$q^{2}$ (sharpened)"), ("box", "uniform in the bounding box"), ("moments", "Gaussian, matched moments"))
LM_CODES = (("tri", "triangle"), ("ntri", "triangle, whitened"), ("rbf", "Gaussian"),
            ("nys", "Gaussian, whitened (Nystr\\\"om)"))


def landmarks_table(L: pd.DataFrame):
    """Median change (x100) and wins against triangle codes on random training points, one row per centre source.

    The median, not the mean: on eight datasets one collapse (the Gaussian codes on loss reserving) dominates a mean."""
    ref = L["tri-random"]
    tex = [r"\begin{tabular}{@{}l" + "c" * len(LM_CODES) + "@{}}", r"\toprule",
           "Centres & " + " & ".join(c for _, c in LM_CODES) + r" \\", r"\midrule"]
    md = ["| Centres | " + " | ".join(c.replace('Nystr\\"om', "Nyström") for _, c in LM_CODES) + " |",
          "|:--" + "|:-:" * len(LM_CODES) + "|"]
    for src, label in LM_CENTRES:
        if not any(f"{code}-{src}" in L for code, _ in LM_CODES):
            continue
        cells = []
        for code, _ in LM_CODES:
            v = f"{code}-{src}"
            if v == "tri-random":
                cells.append("reference")
            elif v in L:
                d = (L[v] - ref) * 100
                cells.append(report_v6.unsign_zero(f"{d.median():+.1f} ({int((d > 1e-9).sum())}/{len(d)})"))
            else:
                cells.append("--")
        tex.append(" & ".join([label] + [report_v6.tex_minus(c) for c in cells]) + r" \\")
        md.append("| " + " | ".join([label.replace("$", "")] + cells) + " |")
    tex += [r"\bottomrule", r"\end{tabular}"]
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "landmarks.tex").write_text("\n".join(tex) + "\n")
    (TAB / "landmarks.md").write_text("\n".join(md) + "\n")


def v4_numbers(out: dict, cmd, pct):
    if "lm" in out:
        L = out["lm"]
        cmd("NLmDatasets", len(L))
        for v in L.columns:
            d = (L[v] - L["tri-random"]) * 100
            cmd(f"Lm{mk(v)}", f"{d.mean():+.1f}")
            cmd(f"NLmWins{mk(v)}", int((d > 1e-9).sum()))
            cmd(f"Lm{mk(v)}Median", f"{d.median():+.1f}")
            cmd(f"Lm{mk(v)}Min", f"{d.min():+.1f}")
        for a, b in (("nys-learned", "nys-random"), ("rbf-random", "tri-random"), ("nys-random", "rbf-random"),
                     ("tri-random", "tri-learned"), ("rbf-random", "rbf-learned")):
            if a in L and b in L:
                d = (L[a] - L[b]) * 100
                cmd(f"Lm{mk(a)}Vs{mk(b)}", f"{d.mean():+.1f}")
                cmd(f"Lm{mk(a)}Vs{mk(b)}Median", f"{d.median():+.1f}")
                cmd(f"NLm{mk(a)}Vs{mk(b)}Wins", int((d > 1e-9).sum()))
    if "mech" in out:
        D, raw = _mech_delta(out), out["mech"]
        cmd("NMechDatasets", len(D))
        for v in D.columns:
            cmd("Mech" + mk(v.replace("@", "_at_").replace("-k=", "_k_").replace("-", "_")), f"{D[v].mean():+.1f}")
        cmd("NMechLearnedWinsMOne", int((raw["learned@1"] > raw["random@1"] + 1e-3).sum()))
        cmd("NMechRandomWinsMEight", int((raw["random@8"] > raw["learned@8"] + 1e-3).sum()))
        d8 = (raw["random@8"] - raw["learned@8"]).dropna().to_numpy()  # a missing set is not a tie
        cmd("MechRandomVsLearnedMEightSignP", report_v6._fmt_p(stats.sign_test(np.where(abs(d8) > 1e-3, d8, 0.0))))
        cmd("MechRandomGainMOneToEight", f"{(D['random@8'] - D['random@1']).mean():.1f}")
        cmd("MechLearnedGainMOneToEight", f"{(D['learned@8'] - D['learned@1']).mean():.1f}")
        cmd("MechRandomOverLearnedMEight", f"{(D['random@8'] - D['learned@8']).mean():+.1f}")
        if "rbf@4" in D:
            cmd("MechRbfOverTri", f"{(D['rbf@4'] - D['random@4']).mean():+.1f}")
            cmd("NMechRbfBeatsTri", int((raw["rbf@4"] > raw["random@4"] + 1e-3).sum()))
            cmd("MechRbfOverTriMedian", f"{(D['rbf@4'] - D['random@4']).median():+.1f}")
        if "bagged@4" in D:
            cmd("MechBaggedOverLearned", f"{(D['bagged@4'] - D['learned@4']).mean():+.1f}")
            cmd("MechBaggedVsRandom", f"{(D['bagged@4'] - D['random@4']).mean():+.1f}")
        if "kpp@4" in D:
            cmd("MechKppVsRandom", f"{(D['kpp@4'] - D['random@4']).mean():+.1f}")
        split = [c for c in D.columns if c.startswith("random-k=")]
        if split:
            m_ = D[split].mean()
            cmd("MechRandomSplitRange", f"{m_.max() - m_.min():.1f}")
            # per dataset: spread across k for random centres, and the learned k=32 vs k=512 gap
            cmd("MechRandomSplitRangeMedian", f"{(D[split].max(axis=1) - D[split].min(axis=1)).median():.1f}")
        if {"learned-k=32", "learned-k=512"} <= set(D.columns):
            cmd("MechLearnedSplitGap", f"{(D['learned-k=512'] - D['learned-k=32']).mean():+.1f}")
        G = out["mech_diag"]
        for fam in ("random", "learned"):
            g = G[G.family == fam]
            cmd(f"MechRank{mk(fam)}MOne", f"{g[g.M == 1]['rank99'].mean():.0f}")
            cmd(f"MechRank{mk(fam)}MEight", f"{g[g.M == 8]['rank99'].mean():.0f}")
            cmd(f"MechDissim{mk(fam)}", f"{1 - g['rho'].mean():.4f}")
    if "act" in out:
        A = out["act"]
        cmd("NActDatasets", len(A))
        for v in ACT_VARIANTS:
            if v in A and v != "triangle":
                dlt = (A[v] - A["triangle"]) * 100
                key = mk(v.replace("-", "_"))
                cmd(f"Act{key}", f"{dlt.mean():+.1f}")
                cmd(f"NActWins{key}", int((dlt > 0.1).sum()))
        if {"softmax", "gaussian"} <= set(A.columns):
            cmd("ActNormCostGauss", f"{((A['softmax'] - A['gaussian']) * 100).mean():+.1f}")
        if {"triangle-norm", "triangle"} <= set(A.columns):
            cmd("ActNormCostTri", f"{((A['triangle-norm'] - A['triangle']) * 100).mean():+.1f}")
            # the caveat on that cost: how often each code's penalty grid was binding at its weak end
            cmd("ActNormWeakFits", int(out["act_weak"].loc["triangle-norm", "sum"]))
            cmd("ActTriWeakFits", int(out["act_weak"].loc["triangle", "sum"]))
            cmd("NActFits", int(out["act_weak"].loc["triangle", "size"]))
    if "trithr" in out and {"mean", "median"} <= set(out["trithr"].columns):
        T = out["trithr"][["mean", "median"]].dropna()
        dlt = (T["median"] - T["mean"]) * 100  # points; gaps under 0.1 count as ties, as on the site
        cmd("NTriThrDatasets", len(T))
        cmd("TriThrMedianWL", f"{int((dlt > 0.1).sum())}/{int((dlt.abs() <= 0.1).sum())}/{int((dlt < -0.1).sum())}")
        cmd("NTriThrMedianWorse", int((dlt < -0.1).sum()))
        cmd("TriThrMedianMinusMean", f"{dlt.mean():+.1f}")
        cmd("TriThrMedianMinusMeanWorst", f"{dlt.min():+.1f}")
        sh = out["trithr_share"]["mean"] * 100  # share of centres switched on by the mean threshold
        cmd("TriThrShareMin", f"{sh.min():.0f}")
        cmd("TriThrShareMax", f"{sh.max():.0f}")
    if "mt" in out:
        mt = out["mt"]
        for d in mt.index.get_level_values(0).unique():
            sub = mt.loc[d]
            cmd(f"MtTasks{mk(d)}", int(out["mt_tasks"][d]))
            for m in sub.index:
                cmd(f"MtAuc{mk(d)}{mk(m)}", f"{sub.loc[m, 'mean_auc']:.4f}")
                sec = sub.loc[m, "seconds"]
                cmd(f"MtSec{mk(d)}{mk(m)}", f"{sec:.0f}" if sec >= 10 else f"{sec:.1f}")
            if {"rsc_shared", "hgb"} <= set(sub.index):
                cmd(f"MtSpeedupHgb{mk(d)}", f"{sub.loc['hgb', 'seconds'] / sub.loc['rsc_shared', 'seconds']:.0f}")
            if {"rsc_shared", "catboost"} <= set(sub.index):
                cmd(f"MtSpeedupCatboost{mk(d)}", f"{sub.loc['catboost', 'seconds'] / sub.loc['rsc_shared', 'seconds']:.0f}")
            if {"rsc_shared", "rsc_logistic"} <= set(sub.index):
                cmd(f"MtSpeedupShared{mk(d)}", f"{sub.loc['rsc_logistic', 'seconds'] / sub.loc['rsc_shared', 'seconds']:.0f}")


def v4_site(out: dict, payload: dict):
    if "mech" in out:
        D = _mech_delta(out)
        payload["mechanism"] = {"n": len(D), "mean_delta": {v: round(float(D[v].mean()), 2) for v in D.columns}}
    if "lm" in out:
        L = out["lm"]
        med = lambda a, b: round(float(((L[a] - L[b]) * 100).median()), 2)  # noqa: E731
        payload["landmarks"] = {"n": len(L), "moments": med("tri-moments", "tri-random"),
                                "nys_learned_vs_random": med("nys-learned", "nys-random"),
                                "tri_random_vs_learned": med("tri-random", "tri-learned")}
    if "act" in out:
        A = out["act"]
        payload["activation"] = {v: round(float(((A[v] - A["triangle"]) * 100).mean()), 2) for v in ACT_VARIANTS if v in A}
        payload["activation"]["n"] = len(A)
        if {"nystrom_l2", "rsc_l2"} <= set(out["mean"].columns):  # what the bump's effect has to be compared with
            lead = (out["mean"]["nystrom_l2"] - out["mean"]["rsc_l2"]).reindex(A.index) * 100
            payload["activation"]["nystrom_lead"] = round(float(lead.mean()), 2)
    if "mt" in out:
        mt = out["mt"].reset_index()
        payload["multitask"] = [{k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in r.items()}
                                for r in mt.to_dict("records")]


# ------------------------------------------------------------------------- v5: noise, appended codes, read-outs
NOISE_METHODS = [("linear_l2", "linear"), ("scf_l2", "SCF (default bank)"), ("scf_ext_l2", "SCF (extended bank)"),
                 ("rsc_l2", "RTC"), ("knn", "kNN"), ("hgb", "grad. boosting")]
NOISE_STYLE = {"scf_ext_l2": dict(color="#9dc8f7", marker="s"), "knn": dict(color=style.INK2, marker="P")}
APP_LEARNERS = [("linear_l2", "linear"), ("knn", "kNN"), ("hgb", "grad. boosting")]
APP_INPUTS = [("raw+tri", "+ 40 triangle columns", style.MAGENTA, "o"), ("raw+code", "+ whole code", style.BLUE, "s")]
RO_PENS = [("l2", "L2"), ("l1", "L1"), ("en", "EN"), ("gl", "GL")]


def v5_results(results_dir: Path, out: dict):
    """Aggregate the noise, append and readouts experiments (each optional) and draw their figure and table."""
    n = load_rows(results_dir, "noise")
    if n:
        N = pd.DataFrame(n)
        out["noise"] = N.groupby(["dataset", "method", "ratio"])["score"].mean().unstack()
    a = load_rows(results_dir, "append")
    if a:
        A = pd.DataFrame(a)
        out["append"] = A.groupby(["dataset", "learner", "inputs"])["score"].mean().unstack()
    r = load_rows(results_dir, "readouts")
    if r:
        R = pd.DataFrame(r)
        out["ro"] = R.groupby(["dataset", "penalty"])["score"].mean().unstack()
        prox = R[R.penalty.isin(["en", "gl"])]
        # The paper counts unconverged *group-lasso* fits, so count those alone; RoProxFits stays EN + GL, the fits
        # behind the "weakest penalty" count.
        gl_nc = R[(R.penalty == "gl") & ~R["converged"].astype(bool)]
        out["ro_conv"] = (len(gl_nc), len(prox))
        out["ro_nc_sets"] = list(gl_nc["dataset"].unique())
        from .heads import GL_GRID

        edge = prox[prox["param"].astype(float) <= min(GL_GRID)]  # selected the weakest penalty in the grid
        share = edge.groupby("dataset").size() / prox.groupby("dataset").size()
        out["ro_edge"] = (len(edge), [d for d in dsorder(share.index) if share.get(d, 0) >= 0.5])
        G = R[R.penalty == "gl"]
        # Share of blocks kept, and of the code's columns in them: a block's columns are its cells, so dropping one
        # fine partition (k = 512) removes far more of the code than dropping a coarse one (k = 8).
        out["ro_gl"] = G.assign(kept=G.groups_kept / G.groups, cols=G.cols_kept / G.n_features).groupby("dataset")[
            ["kept", "cols", "groups_kept", "groups", "param"]].agg(
            {"kept": "mean", "cols": "mean", "groups_kept": "mean", "groups": "first", "param": "median"})
        readouts_table(out)
    if "noise" in out or "append" in out:
        fig_v5(out)


def _noise_delta(out) -> dict:
    """Per method: datasets x ratio, change in score (x100) from the clean data."""
    N = out["noise"]
    return {m: N.xs(m, level="method").sub(N.xs(m, level="method")[0], axis=0) * 100
            for m in N.index.get_level_values("method").unique()}


def _append_delta(out) -> dict:
    """(learner, inputs) -> per-dataset change in score (x100) from the raw inputs alone."""
    A = out["append"]
    res = {}
    for lrn in A.index.get_level_values("learner").unique():
        sub = A.xs(lrn, level="learner")
        for inp in sub.columns:
            if inp != "raw" and sub[inp].notna().any():
                res[(lrn, inp)] = ((sub[inp] - sub["raw"]) * 100).dropna()
    return res


def fig_v5(out: dict):
    panels = [k for k in ("noise", "append") if k in out]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.9, 2.35), squeeze=False)
    for ax, key in zip(axes[0], panels):
        if key == "noise":
            D = _noise_delta(out)
            for m, lab in NOISE_METHODS:
                if m not in D:
                    continue
                st = NOISE_STYLE[m] if m in NOISE_STYLE else dict(color=style.METHOD_COLOR[m], marker=style.METHOD_MARKER[m])
                med = D[m].median()
                ax.plot(med.index, med.to_numpy(), lw=1.6, ms=4.5, label=lab, **st)
            ax.axhline(0, color=style.AXIS, lw=1)
            ratios = sorted(out["noise"].columns)
            ax.set_xticks(ratios, [str(x) for x in ratios])
            ax.set_xlabel("noise columns per real input")
            ax.set_ylabel("change in score (×100), median")
            ax.set_title("a · useless inputs", loc="left")
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo - 0.45 * (hi - lo), hi)  # room for the legend below the steepest line
            ax.legend(fontsize=6, frameon=False, loc="lower left", ncol=2)
        else:
            D = _append_delta(out)
            ylab = []
            y = 0
            ax.axvline(0, color=style.AXIS, lw=1)
            for lrn, llab in APP_LEARNERS[::-1]:
                for inp, ilab, c, mk_ in APP_INPUTS[::-1]:
                    if (lrn, inp) not in D:
                        continue
                    d = D[(lrn, inp)]
                    ax.scatter(d, [y] * len(d), color=c, s=11, alpha=0.5, lw=0, marker=mk_)
                    ax.scatter([d.median()], [y], color=c, s=42, marker="D", edgecolor="white", lw=0.8, zorder=3)
                    ylab.append((y, f"{llab} {ilab}"))
                    y += 1
                y += 0.5
            ax.set_yticks([t for t, _ in ylab], [lab for _, lab in ylab])
            ax.set_xlabel("vs the raw inputs alone (×100)")
            ax.set_title("b · appending codes", loc="left")
            ax.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_v5")


def readouts_table(out: dict):
    """Per dataset: the L2 score, the change (x100) for L1, elastic net and group lasso, and the blocks GL keeps
    with the share of the code's columns in them."""
    R, G = out["ro"], out["ro_gl"]
    names = dsorder(R.index)
    head = ["Dataset", "L2", "L1", "EN", "GL", "GL blocks", "GL cols"]
    tex = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    md = ["| " + " | ".join(head) + " |", "|:--|--:|--:|--:|--:|--:|--:|"]
    for d in names:
        cells = [f"{R.loc[d, 'l2']:.3f}"]
        for p in ("l1", "en", "gl"):
            cells.append(f"{(R.loc[d, p] - R.loc[d, 'l2']) * 100:+.1f}" if p in R and pd.notna(R.loc[d, p]) else "--")
        g = G.loc[d] if d in G.index else None
        cells += [f"{g.groups_kept:.0f}/{g.groups:.0f}", f"{100 * g.cols:.0f}%"] if g is not None else ["--", "--"]
        tex.append(" & ".join([DS_SHORT.get(d, d)] + cells).replace("%", r"\%") + r" \\")
        md.append("| " + " | ".join([DS_SHORT.get(d, d)] + cells) + " |")
    tex += [r"\bottomrule", r"\end{tabular}"]
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "readouts.tex").write_text("\n".join(tex) + "\n")
    (TAB / "readouts.md").write_text("\n".join(md) + "\n")


def v5_numbers(out: dict, cmd, pct):
    if "noise" in out:
        D = _noise_delta(out)
        cmd("NNoiseDatasets", len(out["noise"].index.get_level_values("dataset").unique()))
        for m, d in D.items():
            for r in d.columns:
                if r:
                    cmd(f"Noise{mk(m)}R{mk(str(r))}", f"{d[r].median():+.1f}")
                    cmd(f"NoiseWorst{mk(m)}R{mk(str(r))}", f"{d[r].min():+.1f}")
        top = max(out["noise"].columns)
        for m, d in D.items():  # per dataset, at the largest ratio: the cases the text names
            for ds, v in d[top].items():
                cmd(f"Noise{mk(m)}{mk(ds)}R{mk(str(top))}", f"{v:+.1f}")
        if {"scf_l2", "hgb"} <= set(D):
            cmd("NoiseHgbBeatsScf", int((D["hgb"][top] > D["scf_l2"][top]).sum()))
        if {"scf_l2", "scf_ext_l2"} <= set(D):
            cmd("NoiseExtBeatsScf", int((D["scf_ext_l2"][top] > D["scf_l2"][top]).sum()))
        if {"scf_l2", "rsc_l2"} <= set(D):
            cmd("NoiseRscBeatsScf", int((D["rsc_l2"][top] > D["scf_l2"][top]).sum()))
        cmd("NoiseTopRatio", int(top))
    if "append" in out:
        D = _append_delta(out)
        cmd("NAppendDatasets", len(out["append"].index.get_level_values("dataset").unique()))
        for (lrn, inp), d in D.items():
            key = f"App{mk(lrn)}{mk(inp.replace('raw+', ''))}"
            cmd(key, f"{d.median():+.1f}")
            cmd(key + "Wins", int((d > 1e-9).sum()))
            cmd(key + "Min", f"{d.min():+.1f}")
            cmd(key + "Max", f"{d.max():+.1f}")
            for ds, v in d.items():
                cmd(f"{key}{mk(ds)}", f"{v:+.1f}")
    if "ro" in out:
        R, G = out["ro"], out["ro_gl"]
        cmd("NRoDatasets", len(R))
        for p in ("l1", "en", "gl"):
            if p in R:
                d = (R[p] - R["l2"]) * 100
                cmd(f"Ro{mk(p)}", f"{d.median():+.1f}")
                cmd(f"Ro{mk(p)}Wins", int((d > 1e-9).sum()))
                cmd(f"Ro{mk(p)}Min", f"{d.min():+.1f}")
        cmd("RoNotConverged", out["ro_conv"][0])
        cmd("RoProxFits", out["ro_conv"][1])
        cmd("RoEdgeFits", out["ro_edge"][0])
        cmd("RoEdgeSets", ", ".join(DS_SHORT.get(d, d) for d in out["ro_edge"][1]) or "none")
        cmd("RoNotConvergedSets", ", ".join(DS_SHORT.get(d, d) for d in sorted(
            {r for r in out.get("ro_nc_sets", [])})) or "none")
        cmd("RoGlKeptMedian", f"{100 * G['kept'].median():.0f}")
        cmd("RoGlKeptMin", f"{100 * G['kept'].min():.0f}")
        cmd("RoGlBlocks", int(G["groups"].max()))
        cmd("RoGlColsMedian", f"{100 * G['cols'].median():.0f}")
        cmd("RoGlColsMin", f"{100 * G['cols'].min():.0f}")
        cmd("RoGlColsMinSet", DS_SHORT.get(G["cols"].idxmin(), G["cols"].idxmin()))


def fig_random_kernel(results_dir: Path, out: dict):
    p = results_dir / "arrays" / "illus_kernel.npz"
    if not p.exists():
        return
    z = np.load(p)
    a = 0  # anchor on the upper moon
    panels = [("K_rv_M1", "random Voronoi, M = 1"), ("K_rv_M4", "M = 4"), ("K_rv_M16", "M = 16"),
              ("K_rv_M256", "M = 256"), ("K_km_M64", "64 re-seeded k-means"), ("K_scf_hard", "heterogeneous bank"),
              ("K_rbf", "RBF kernel")]
    n = z["gx"].shape[0]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.9, 1.3))
    cm = style.sequential_cmap()
    sub = np.random.default_rng(0).choice(len(z["y"]), 300, replace=False)
    for ax, (key, title) in zip(axes, panels):
        ax.imshow(z[key][a].reshape(n, n), origin="lower", cmap=cm, vmin=0, vmax=1, interpolation="nearest",
                  extent=(z["gx"].min(), z["gx"].max(), z["gy"].min(), z["gy"].max()))
        ax.scatter(z["X"][sub, 0], z["X"][sub, 1], s=0.6, c=style.INK2, lw=0, alpha=0.6)
        ax.scatter(*z["anchors"][a], s=22, marker="*", color=style.RED, edgecolor="white", lw=0.5)
        ax.set_title(title, fontsize=6.6, fontweight="normal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.tight_layout(pad=0.15, w_pad=0.25)
    save(fig, "fig_random_kernel")


def fig_probe(results_dir: Path):
    """Linear probe on two representations of two rings: score maps with the decision boundary."""
    p = results_dir / "arrays" / "illus_probe.npz"
    if not p.exists():
        return
    z = np.load(p)
    n = z["gx"].shape[0]
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.4))
    for ax, key, acc, title in ((axes[0], "raw", "acc_raw", "linear probe on raw (x, y)"),
                                (axes[1], "code", "acc_code", "linear probe on the cluster code")):
        S = np.tanh(z[f"{key}_grid"].reshape(n, n) / 2.5)
        ax.contourf(z["gx"], z["gy"], S, levels=np.linspace(-1, 1, 11), cmap=style.diverging_cmap(), alpha=0.85)
        ax.contour(z["gx"], z["gy"], S, levels=[0], colors=style.INK, linewidths=1.0)
        sub = np.random.default_rng(0).choice(len(z["y"]), 500, replace=False)
        ax.scatter(z["X"][sub, 0], z["X"][sub, 1], c=np.where(z["y"][sub] == 1, style.BLUE, style.RED), s=2, lw=0)
        ax.set_title(f"{title}: {100 * float(z[acc]):.0f}%", fontsize=7.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_aspect("equal")
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_probe")


def fig_triangle(results_dir: Path):
    """One k-means on a line: a centre's one-hot box against its triangle tent, all the tents, and the
    staircase and bent-line read-outs of a sine wave from the two codes of the same k centres."""
    p = results_dir / "arrays" / "illus_triangle.npz"
    if not p.exists():
        return
    z = np.load(p)
    g, C, j = z["grid"], z["centres"], 2  # j: the centre singled out in panel (a)
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.15))
    ax = axes[0]
    ax.fill_between(g, z["hard"][:, j], step="mid", color=style.GRID, lw=0, label="one-hot")
    ax.plot(g, z["hard"][:, j], color=style.INK2, lw=1.0, drawstyle="steps-mid")
    ax.plot(g, z["tri"][:, j], color=style.MAGENTA, lw=2.0, label="triangle")
    ax.set_title("(a) the third centre: box against tent", fontsize=7.5)
    ax.legend(loc="upper right", fontsize=6.5)
    ax = axes[1]
    for i in range(int(z["k"])):
        ax.plot(g, z["tri"][:, i], color=style.MAGENTA if i == j else style.AXIS, lw=2.0 if i == j else 1.2)
    ax.set_title(f"(b) all {int(z['k'])} triangle scores", fontsize=7.5)
    ax = axes[2]
    sub = np.random.default_rng(0).choice(len(z["x"]), 150, replace=False)
    ax.scatter(z["x"][sub], z["y"][sub], s=2, color=style.AXIS, lw=0)
    ax.plot(g, z["target"], color=style.INK, lw=0.8, ls=(0, (3, 2)), label="target")
    ax.plot(g, z["pred_hard"], color=style.INK2, lw=1.2, label=f"one-hot, $R^2$ = {float(z['r2_hard']):.2f}")
    ax.plot(g, z["pred_tri"], color=style.MAGENTA, lw=2.0, label=f"triangle, $R^2$ = {float(z['r2_tri']):.2f}")
    ax.set_title(f"(c) same {int(z['k'])} centres, two codes", fontsize=7.5)
    ax.legend(loc="lower left", fontsize=6)
    for ax in axes:
        for c in C:
            ax.axvline(c, color=style.GRID, lw=0.8, zorder=0)
        ax.plot(C, np.full_like(C, ax.get_ylim()[0]), "|", color=style.INK, ms=6, clip_on=False)
        ax.set_xlim(0, 1)
        ax.set_xlabel("$x$")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_triangle")


def fig_centre_law():
    """Illustration of the centre law, from synthetic data only (fixed seed, no results files): on a line with 90%
    of the points in [0, 1] and 10% in [1, 2], random training points crowd the dense half while k-means spreads
    its centres more evenly, and the same ridge read-out (same penalty) of the triangle code then fits a bump in
    the dense half better with random centres and a bump in the sparse half better with k-means centres."""
    from sklearn.cluster import KMeans
    from sklearn.linear_model import Ridge

    from .encoders import triangle

    rng = np.random.default_rng(0)

    def sample(m):
        return np.where(rng.random(m) < 0.9, rng.uniform(0, 1, m), rng.uniform(1, 2, m))

    X, Xte, g = sample(2000), sample(5000), np.linspace(0, 2, 801)
    k, draws, lam, noise, width = 32, 4, 3.0, 0.15, 0.06
    sets = {"random": [X[rng.choice(len(X), k, replace=False)] for _ in range(draws)],
            "k-means": [KMeans(k, n_init=1, random_state=s).fit(X[:, None]).cluster_centers_.ravel()
                        for s in range(draws)]}
    colors = {"random": style.MAGENTA, "k-means": style.BLUE}

    def code(centre_sets, Q):  # one triangle block per centre set, scaled by its maximum on the training rows
        blocks = []
        for C in centre_sets:
            div = float(triangle(np.abs(X[:, None] - C[None, :])).max()) or 1.0
            blocks.append(triangle(np.abs(Q[:, None] - C[None, :])) / div)
        return np.hstack(blocks)

    def bump(x, c):
        return np.exp(-((x - c) ** 2) / (2 * width**2))

    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.25))
    ax = axes[0]
    ax.hist(X, bins=40, range=(0, 2), density=True, color=style.GRID, lw=0)
    for level, (name, S) in zip((1.45, 1.22), sets.items()):
        C = np.concatenate(S)
        ax.plot(C, np.full_like(C, level), "|", color=colors[name], ms=7,
                label=f"{name}: {100 * np.mean(C < 1):.0f}% in the dense half")
    ax.set_ylim(0, 2.05)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_title("(a) the data and where centres land", fontsize=7.5)
    ax.legend(loc="upper center", fontsize=6, handlelength=0.8)
    for ax, c, title, loc in ((axes[1], 0.5, "(b) a bump where the data are dense", "upper right"),
                              (axes[2], 1.5, "(c) a bump where the data are sparse", "upper left")):
        y = bump(X, c) + rng.normal(0, noise, len(X))
        sub = rng.choice(len(X), 300, replace=False)
        ax.scatter(X[sub], y[sub], s=2, color=style.AXIS, lw=0)
        ax.plot(g, bump(g, c), color=style.INK, lw=0.8, ls=(0, (3, 2)), label="target")
        t = bump(Xte, c)
        for name, S in sets.items():
            m = Ridge(alpha=lam).fit(code(S, X), y)
            r2 = 1 - float(np.mean((m.predict(code(S, Xte)) - t) ** 2) / np.var(t))
            ax.plot(g, m.predict(code(S, g)), color=colors[name], lw=1.6, label=f"{name}, $R^2$ = {r2:.2f}")
        ax.set_title(title, fontsize=7.5)
        ax.legend(loc=loc, fontsize=6)
    for ax in axes:
        ax.axvspan(1, 2, color=style.GRID, alpha=0.35, lw=0, zorder=0)
        ax.set_xlim(0, 2)
        ax.set_xlabel("$x$")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_centre_law")


def fig_views():
    """The student guide's running example (four points, three centres) seen five ways, from fixed toy
    coordinates only (no results files): (a) cells as a lookup table, (b) distances to centres, (c) the triangle
    kernel to one point, (d) the share of all six random two-centre draws that put a place with that point, and
    (e) Monte Carlo estimates of one entry from different draws against one draw repeated."""
    from matplotlib.patheffects import withStroke

    halo = [withStroke(linewidth=2.2, foreground=style.PAPER)]  # keeps labels readable on dark cells and over lines
    mu = np.array([[2.0, 0.0], [7.0, 0.0], [9.0, 12.0]])
    P = np.array([[0.0, 0.0], [4.0, 0.0], [7.0, 12.0], [9.0, 0.0]])
    j = 1  # the point singled out (P2)
    gx, gy = np.meshgrid(np.linspace(-1.5, 12.5, 281), np.linspace(-3.0, 14.5, 351))
    G = np.c_[gx.ravel(), gy.ravel()]

    def tri(X):  # triangle code of the rows of X around the three centres
        z = np.linalg.norm(X[:, None, :] - mu[None, :, :], axis=2)
        return np.maximum(z.mean(1, keepdims=True) - z, 0.0)

    cell = np.linalg.norm(G[:, None, :] - mu[None, :, :], axis=2).argmin(1).reshape(gx.shape)
    draws = [(a, b) for a in range(4) for b in range(a + 1, 4)]

    def nearest(X, d):
        return np.array(d)[np.linalg.norm(X[:, None, :] - P[None, list(d), :], axis=2).argmin(1)]

    share = np.mean([nearest(G, d) == nearest(P[j:j + 1], d)[0] for d in draws], axis=0).reshape(gx.shape)
    hit = np.array([nearest(P[[j, 3]], d)[0] == nearest(P[[j, 3]], d)[1] for d in draws], float)  # P2 with P4
    seq = matplotlib.colors.ListedColormap([style.PAPER] + style.SEQ)
    # two rows, so that the labels stay readable at the width of the text column
    fig, named = plt.subplot_mosaic([["a", "b", "c"], ["d", "e", "e"]], figsize=(7.2, 5.6))
    axes = list(named.values())

    def scene(ax, fixed=True):  # with the three fixed centres and their walls, or (view 4) with neither
        if fixed:
            ax.contour(gx, gy, cell, levels=[0.5, 1.5], colors=style.INK2, linewidths=0.8)
            ax.plot(*mu.T, "x", color=style.INK, ms=6, mew=1.6)
        ax.plot(*P.T, "o", color=style.MAGENTA, ms=5, mec=style.INK, mew=0.6)
        for i, p in enumerate(P):
            ax.annotate(f"P{i + 1}", p, xytext=(-4, -12) if p[1] < 6 else (-5, 6), textcoords="offset points",
                        fontsize=8, color=style.INK, path_effects=halo)
        for i, m in enumerate(mu if fixed else []):
            ax.annotate(f"$\\mu_{i + 1}$", m, xytext=(-4, 6) if m[1] < 6 else (4, 4), textcoords="offset points",
                        fontsize=8, color=style.INK2, path_effects=halo)
        ax.set_xlim(-1.5, 12.5)
        ax.set_ylim(-3.0, 14.5)
        ax.set_aspect("equal")
        ax.set_xticks([0, 5, 10])
        ax.set_yticks([0, 5, 10])
        ax.tick_params(labelsize=6.5, length=2, pad=1)

    ax = axes[0]
    ax.contourf(gx, gy, cell, levels=[-0.5, 0.5, 1.5, 2.5], colors=[style.tint(style.BLUE), style.tint(style.ORANGE), style.tint(style.AQUA)])
    scene(ax)
    for (x, yy), v in zip([(0.2, 7.0), (10.6, 4.5), (3.6, 12.2)], [2, 4, 8]):  # each cell's average label
        ax.text(x, yy, str(v), fontsize=13, ha="center", va="center", color=style.INK, weight="bold")
    ax.set_title("(a) lookup table", fontsize=9)
    ax = axes[1]
    scene(ax)
    for m, d in zip(mu, (2, 3, 13)):
        ax.plot([P[j, 0], m[0]], [P[j, 1], m[1]], color=style.MAGENTA, lw=1.2, zorder=0)
        mid = (P[j] + m) / 2
        ax.text(mid[0] + {2: -0.7, 3: 0.5, 13: 0.6}[d], mid[1] + (0.0 if d == 13 else -2.2), str(d), fontsize=8.5,
                ha="left" if d == 13 else "center", color=style.MAGENTA if d != 13 else style.INK, path_effects=halo)
    ax.text(-1.0, 3.6, "t(P2)\n= (4, 3, 0)", fontsize=8, ha="left", color=style.INK, path_effects=halo)
    ax.set_title("(b) distances to centres", fontsize=9)
    ax = axes[2]
    ax.contourf(gx, gy, (tri(G) @ tri(P[j:j + 1]).T).reshape(gx.shape), levels=8, cmap=seq)
    scene(ax)
    ax.plot(*P[j], "o", ms=10, mfc="none", mec=style.INK, mew=0.8)
    ax.set_title("(c) triangle kernel to P2", fontsize=9)
    ax = axes[3]
    # one tint per share, 1/6 to 6/6 (no place in the window has a share of 0, so none is white)
    ax.contourf(gx, gy, share, levels=[(k + 0.5) / 6 for k in range(7)], colors=[style.SEQ[k] for k in (0, 1, 2, 3, 5, 6)])
    scene(ax, fixed=False)
    ax.plot(*P[j], "o", ms=10, mfc="none", mec=style.INK, mew=0.8)
    ax.set_title("(d) 6 random draws: share with P2", fontsize=9)
    ax = axes[4]
    rng = np.random.default_rng(0)
    Ms = np.arange(1, 31)
    for r in range(8):
        picks = hit[rng.integers(0, len(draws), Ms[-1])]
        ax.plot(Ms, np.cumsum(picks) / Ms, color=style.MAGENTA, lw=1.0, alpha=0.8,
                label="independent random draws" if r == 0 else None)
    for v in (0.0, 1.0):
        ax.plot(Ms, np.full(len(Ms), v), color=style.BLUE, lw=1.8, label="one draw, repeated" if v == 0 else None)
    ax.axhline(4 / 6, color=style.INK, lw=1.0, ls=(0, (3, 2)), label="average of all 6 = 4/6")
    ax.set_ylim(-0.08, 1.45)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlim(1, Ms[-1])
    ax.set_xlabel("draws averaged, $M$", fontsize=8)
    ax.set_ylabel("estimate, P2 with P4", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(loc="upper center", fontsize=7.5, ncol=1, handlelength=1.6, frameon=False)
    ax.set_title("(e) a crowd of draws", fontsize=9)
    fig.tight_layout(w_pad=0.8, h_pad=1.2)
    titles = {ax: ax.get_title() for ax in axes}
    for letter, panel in named.items():  # each view's box in the guide shows its own panel, without the letter
        for ax in axes:
            ax.set_visible(ax is panel)
        panel.set_title(titles[panel][4].upper() + titles[panel][5:], fontsize=9)
        save(fig, f"fig_view_{letter}", panel)
    for ax in axes:
        ax.set_visible(True)
        ax.set_title(titles[ax], fontsize=9)
    save(fig, "fig_views")


# The student guide's one-dimensional example: three clusterings of [0, 1], and the ridge weights the guide prints.
# The weights are the limit of a small penalty, rounded to three decimals; tests/test_guide.py checks both.
STAIR_CUTS = ((0.5,), (0.33, 0.67), (0.25, 0.5, 0.75))
STAIR_WEIGHTS = ((-0.112, 0.112), (-0.125, 0.0, 0.125), (-0.138, 0.027, -0.027, 0.138))
STAIR_INTERCEPT = 0.5


def stair_code(x) -> list[np.ndarray]:
    """One-hot blocks of the points ``x``, one block per clustering of the one-dimensional example."""
    return [np.eye(len(c) + 1)[np.searchsorted(c, np.atleast_1d(x), side="right")] for c in STAIR_CUTS]


def fig_staircase():
    """The student guide's one-dimensional example, from fixed toy cuts only (no results files): (a) three
    clusterings of [0, 1] on aligned number lines, (b) each fitted alone to y = x, (c) the three staircases a joint
    fit adds up, and (d) their sum, which changes value at every cut of every clustering."""
    colors = [style.BLUE, style.ORANGE, style.AQUA]
    x = np.linspace(0, 1, 2001)
    blocks = stair_code(x)
    every = sorted({c for cs in STAIR_CUTS for c in cs})
    points = (0.30, 0.34)
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 4.5))
    ax = axes[0, 0]
    for m, (cs, col) in enumerate(zip(STAIR_CUTS, colors)):
        edges, y = (0.0, *cs, 1.0), 2 - m
        for c, (lo, hi) in enumerate(zip(edges, edges[1:])):
            ax.fill_between([lo, hi], y - 0.24, y + 0.24, color=style.tint(col, 0.8), lw=0)
            at = 0.35 if lo > points[1] or hi - lo > 0.3 else 0.72  # keep the number off the two marked points
            ax.text(lo + at * (hi - lo), y, str(c + 1), ha="center", va="center", fontsize=8, color=style.INK)
        for c in cs:
            ax.plot([c, c], [y - 0.24, y + 0.24], color=col, lw=2.0)
        ax.text(-0.03, y, f"$\\pi_{m + 1}$", ha="right", va="center", fontsize=8.5, color=style.INK)
    for v, ha, dx in ((points[0], "right", -0.006), (points[1], "left", 0.006)):
        ax.plot([v, v], [-0.4, 2.42], color=style.INK, lw=0.9, ls=(0, (2, 2)))
        ax.text(v + dx, 2.5, f"{v:.2f}", ha=ha, va="bottom", fontsize=6.5, color=style.INK)
    ax.set_ylim(-0.45, 2.85)
    ax.set_yticks([])
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.set_title("(a) three clusterings, with cell numbers", fontsize=7.5)
    ax = axes[0, 1]
    for m, (cs, B, col) in enumerate(zip(STAIR_CUTS, blocks, colors)):
        edges = np.array([0.0, *cs, 1.0])
        middles = (edges[:-1] + edges[1:]) / 2  # the best single value for y = x on an interval is its middle
        ax.plot(x, B @ middles, color=col, lw=1.4, label=f"$\\pi_{m + 1}$ alone: {len(cs) + 1} steps")
    ax.set_title("(b) each clustering fitted alone", fontsize=7.5)
    ax = axes[1, 0]
    for m, (B, w, col) in enumerate(zip(blocks, STAIR_WEIGHTS, colors)):
        ax.plot(x, B @ np.array(w), color=col, lw=1.4, label=f"weight from $\\pi_{m + 1}$")
    ax.axhline(0, color=style.AXIS, lw=0.6, zorder=0)
    ax.set_title("(c) fitted together: one weight from each", fontsize=7.5)
    ax = axes[1, 1]
    score = np.hstack(blocks) @ np.concatenate(STAIR_WEIGHTS) + STAIR_INTERCEPT
    ax.plot(x, score, color=style.MAGENTA, lw=2.0, label=f"sum of the three, plus $b$: {len(every) + 1} steps")
    for v in points:
        ax.plot(v, score[np.searchsorted(x, v)], "o", color=style.INK, ms=3.5, zorder=3)
    ax.set_title("(d) their sum: a finer staircase", fontsize=7.5)
    for ax in axes.flat:
        if ax in (axes[0, 1], axes[1, 1]):
            ax.plot(x, x, color=style.INK, lw=0.8, ls=(0, (3, 2)), label="target $y = x$")
            ax.set_ylim(-0.05, 1.05)
        if ax is not axes[0, 0]:
            for c in every:
                ax.axvline(c, color=style.GRID, lw=0.8, zorder=0)
            ax.legend(loc="upper left" if ax is axes[1, 0] else "lower right", fontsize=6, handlelength=1.4,
                      frameon=False)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, *every, 1])
        ax.set_xticklabels(["0", *(f"{c:.2f}" for c in every), "1"])
        ax.tick_params(labelsize=6)
        ax.set_xlabel("$x$", fontsize=7)
    fig.tight_layout(w_pad=1.2, h_pad=1.2)
    save(fig, "fig_staircase")


def fig_splits():
    """The two splits the student guide keeps apart: whole datasets into exploration and held-out sets (which ideas
    may be tested where), and the rows of one dataset into fitting, validation and test rows (what a model may see)."""
    n, explore = len(REGISTRY), len(report_v6.EXPLORATION)
    held = n - explore
    fig, axes = plt.subplots(2, 1, figsize=(6.9, 3.1), gridspec_kw={"height_ratios": [1.29, 1.94]})

    def bar(ax, parts, title):
        left = 0.0
        for share, color, name, use in parts:
            ax.barh(0, share, left=left, height=0.5, color=style.tint(color, 0.72), edgecolor="white", lw=2)
            ax.text(left + share / 2, 0, name, ha="center", va="center", fontsize=7, color=style.INK)
            ax.text(left + share / 2, -0.36, use, ha="center", va="top", fontsize=6.3, color=style.INK2)
            left += share
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.95, 0.34)
        ax.axis("off")
        ax.set_title(title, fontsize=7.8, loc="left")

    bar(axes[0], [(explore / n, style.ORANGE, f"{explore} exploration", "find ideas,\nchoose variants"),
                  (held / n, style.BLUE, f"{held} held out",
                   "test the planned comparisons, under a rule fixed in advance")],
        f"Split 1: the {n} datasets. Which data may an idea be tested on?")
    # centres are fitted before heads.inner_split carves out the validation rows, so they may use all training inputs;
    # some encoders fit on a random subsample of them (max_fit in encoders.py)
    bar(axes[1], [(0.64, style.AQUA, "fitting rows (64%)", "fit the weights, once\nfor every penalty in the grid"),
                  (0.16, style.YELLOW, "validation (16%)", "choose the\npenalty"),
                  (0.20, style.MAGENTA, "test rows (20%)", "score once,\nat the end")],
        "Split 2: the rows of one dataset, redone for every seed. What may a model see?")
    axes[1].annotate("", (0.003, -1.02), (0.797, -1.02),
                     arrowprops={"arrowstyle": "<->", "color": style.INK2, "lw": 0.8})
    axes[1].text(0.4, -1.1, "training rows (80%): the centres come from these inputs, without labels;"
                 "\nafter the penalty is chosen, the weights are refitted on all of them", ha="center", va="top",
                 fontsize=6.3, color=style.INK2)
    axes[1].set_ylim(-1.6, 0.34)
    fig.tight_layout(h_pad=0.6)
    save(fig, "fig_splits")


def fig_random_curves(out: dict):
    if "random_curves" not in out:
        return
    c = out["random_curves"].reset_index()
    ref = out["random_raw"]["scf"]
    ref = ref[ref > 0.1]  # a ratio to a near-zero or negative R^2 is meaningless
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    for fam, col, lab in (("random-voronoi", style.ORANGE, "random Voronoi"), ("kmeans", style.BLUE, "re-seeded k-means")):
        sel = c[(c.family == fam) & c.dataset.isin(ref.index)]
        if sel.empty:
            continue
        rel = sel.assign(rel=sel["score"] / sel["dataset"].map(ref))
        for _, g in rel.groupby("dataset"):
            ax.plot(g["M"], g["rel"], color=col, lw=0.7, alpha=0.35)
        m = rel.groupby("M")["rel"].median()
        ax.plot(m.index, m.values, color=col, lw=2.2, marker="o", ms=3.5, label=lab)
    ax.axhline(1, color=style.AXIS, lw=1, ls=(0, (2, 2)))
    ax.set_xscale("log", base=4)
    ax.set_xlabel("# partitions M (k = 64 cells each)")
    ax.set_ylabel("score / full-bank score")
    ax.legend(loc="lower right")
    save(fig, "fig_random_curves")
    c = c[c.dataset.isin(ref.index)]
    med = c.assign(rel=c["score"] / c["dataset"].map(ref)).groupby(["family", "M"])["rel"].median()
    out["random_curve_median"] = med


# --------------------------------------------------------------------- site


def _r(a, nd=3):
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def site_costs(profile: dict) -> dict:
    """Summarise the website's separate HIGGS profile. Never mix its fits into the benchmark."""
    meta = {k: v for k, v in profile.items() if k not in ("rows", "columns")}
    rows = pd.DataFrame(profile["rows"], columns=profile["columns"])
    groups = rows.groupby(["n", "d", "m", "method"])
    seeds = sorted(meta["seeds"])
    if any(sorted(group.seed) != seeds for _, group in groups):
        raise ValueError("Incomplete or repeated seeds in the site cost profile")
    summary = groups.agg(correct=("correct", "sum"), seconds=("seconds", "median"), peak=("peak_bytes", "median"))
    summary["accuracy"] = summary.pop("correct") / (meta["n_test"] * len(seeds))
    summary["mib"] = summary.pop("peak") / 2**20
    return {**meta, "rows": summary.reset_index().to_dict("records")}


def site_data(out: dict, results_dir: Path):
    SITE_DATA.mkdir(parents=True, exist_ok=True)
    from .stack import AXIS_FAMILIES, RANDOM_TRIANGLE_BANK
    rv = RANDOM_TRIANGLE_BANK["random-voronoi"]
    rsc = {"n_draws": rv["n_draws"], "ks": ", ".join(map(str, rv["ks"])), "cols": f"{rv['n_draws'] * sum(rv['ks']):,}"}
    scf = {"cols": f"{int(round(out['gran_cols'].get(1.0, 0), -2)):,}"} if out.get("gran_cols") is not None else {}
    payload = {"bank": {**_BANK, **AXIS_FAMILIES, "rsc": rsc, "scf": scf}}  # the cards and texts on the site read the bank settings from here
    if "mean" in out:
        mean, std = out["mean"], out["std"]
        man = json.loads((results_dir / "data_manifest.json").read_text()) if (results_dir / "data_manifest.json").exists() else {}
        payload["benchmark"] = {
            "methods": [{"id": m, "name": PRETTY[m]} for m in mean.columns],
            "datasets": [{"id": d, "name": DS_PRETTY[d], "task": REGISTRY[d].task, "difficulty": REGISTRY[d].difficulty,
                          "domain": REGISTRY[d].domain, "metric": metric_of(d), "n": man.get(d, {}).get("n"),
                          "d": man.get(d, {}).get("d"), "pos_rate": _pos_rate(d),
                          "large": REGISTRY[d].max_n == LARGE_N} for d in mean.index],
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
    payload["svm_max_n"] = SVM_MAX_N
    from .methods import TABICL_MAX_FEATURES, TABPFN_MAX_CLASSES, TABPFN_MAX_FEATURES, TABPFN_MAX_N
    payload["tabpfn_max_n"], payload["tabpfn_max_classes"] = TABPFN_MAX_N, TABPFN_MAX_CLASSES
    payload["tabpfn_max_features"], payload["tabicl_max_features"] = TABPFN_MAX_FEATURES, TABICL_MAX_FEATURES
    if out.get("fam_ho"):  # the planned comparisons, one difference per held-out dataset, for the front and evidence pages
        payload["planned"] = [
            {"a": a, "b": b, "win": s["w"], "tie": s["t"], "loss": s["l"], "hl": round(s["hl"], 3),
             "lo": round(s["hl_lo"], 3), "hi": round(s["hl_hi"], 3), "p": s["p_sign_holm"],
             "verdict": report_v6.verdict(s, a, b), "diff": {d: round(float(v), 4) for d, v in s["d"].items()}}
            for (a, b), s in out["fam_ho"].items()]
    if "ablation" in out:
        D = out["ablation"]
        payload["ablation"] = {c: round(float(D[c].mean()), 4) for c in D.columns}
        payload["ablation_n"] = int(len(D))
    if "attr_gran" in out:
        payload["attr_fine"] = [round(float(out["attr_gran"][">160"].min()), 3), round(float(out["attr_gran"][">160"].max()), 3)]
    if "winners" in out:
        payload["winners"] = {d: m for d, m in out["winners"].items()}
        payload["kinds"] = KIND
    for key in ("combine", "random"):
        if key in out:
            D = out[key]
            payload[key] = {"cols": list(D.columns), "rows": {d: {c: (None if pd.isna(v) else round(float(v), 4))
                                                                    for c, v in r.items()} for d, r in D.iterrows()},
                            "raw": {d: {c: (None if pd.isna(v) else round(float(v), 4)) for c, v in r.items()}
                                    for d, r in out[key + "_raw"].iterrows()}}
    if "random_curves" in out:
        rc = out["random_curves"].reset_index()
        payload["random_curves"] = {d: {f: _r(g.sort_values("M")[["M", "score"]].to_numpy(), 4)
                                        for f, g in gd.groupby("family")} for d, gd in rc.groupby("dataset")}
    if "label_eff" in out:
        le = out["label_eff"].reset_index()
        payload["label_eff"] = {d: {m: _r(g.sort_values("fraction")[["fraction", "score"]].to_numpy(), 4)
                                    for m, g in gd.groupby("method")} for d, gd in le.groupby("dataset")}
    v3_site(out, payload, results_dir)
    v4_site(out, payload)
    (SITE_DATA / "results.json").write_text(json.dumps(payload))
    profile = ROOT / "site" / "cost-profile.json"  # recorded separately by scripts/profile_site_costs.py
    if profile.is_file():
        (SITE_DATA / "costs.json").write_text(json.dumps(site_costs(json.loads(profile.read_text()))))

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
            "cells": [int(c) for c in z["cells"]] if "cells" in z else None,
            "points": _r(z["Xtr"][sub], 3), "y": z["ytr"][sub].astype(int).tolist(),
        }
        (SITE_DATA / "tower.json").write_text(json.dumps(tower))
    helix_scene(results_dir)
    illus_scenes(results_dir)


def illus_scenes(results_dir: Path):
    """Site data for the random-partition-kernel and linear-probe scenes (arrays from the illustrations run)."""
    p = results_dir / "arrays" / "illus_kernel.npz"
    if p.exists():
        z = np.load(p)
        sub = np.random.default_rng(0).choice(len(z["y"]), 700, replace=False)
        n = z["gx"].shape[0]
        # every second grid line, keeping both edges so the extent below is exact; rows are flipped from
        # meshgrid order (row 0 = lowest y) to the page's order (row 0 = top), as the random mode uses
        idx = np.linspace(0, n - 1, n // 2).round().astype(int)
        lab = z["km_grid_labels"].reshape(len(z["km_grid_labels"]), n, n)[:, idx][:, :, idx][:, ::-1, :]
        kern = {"grid": int(lab.shape[1]), "extent": [float(z["gx"].min()), float(z["gx"].max()),
                                                       float(z["gy"].min()), float(z["gy"].max())],
                "points": _r(z["X"][sub], 3), "y": z["y"][sub].astype(int).tolist(), "k": int(z["k"]),
                "km_labels": [lb.ravel().astype(int).tolist() for lb in lab],
                "km_centres": _r(z["km_centres"], 3), "data": _r(z["X"], 3)}
        (SITE_DATA / "kernel.json").write_text(json.dumps(kern))
    p = results_dir / "arrays" / "illus_probe.npz"
    if p.exists():
        z = np.load(p)
        n = z["gx"].shape[0]
        sub = np.random.default_rng(0).choice(len(z["y"]), 800, replace=False)
        probe = {"grid": n, "extent": [float(z["gx"].min()), float(z["gx"].max()), float(z["gy"].min()),
                                         float(z["gy"].max())],
                 "points": _r(z["X"][sub], 3), "y": z["y"][sub].astype(int).tolist(),
                 "raw_pts": _r(z["raw_pts"][sub], 3), "code_pts": _r(z["code_pts"][sub], 3),
                 "raw_grid": _r(z["raw_grid"], 3), "code_grid": _r(z["code_grid"], 3),
                 "acc_raw": float(z["acc_raw"]), "acc_code": float(z["acc_code"]), "n_cols": int(z["n_cols"]),
                 "acc_raw_train": float(z["acc_raw_train"]), "acc_code_train": float(z["acc_code_train"]),
                 "n_train": int(z["n_train"])}
        if "contrib" in z.files:  # v3: one coarse clustering for contrast, and each score split by clustering
            tags = [str(t) for t in z["tags"]]
            one = tags.index(str(z["one_tag"]))
            probe.update({"one_tag": str(z["one_tag"]), "acc_one": float(z["acc_one"]),
                          "one_pts": _r(z["one_pts"][sub], 3), "one_grid": _r(z["one_grid"], 3),
                          "one_cells": z["grid_labels"][one].astype(int).tolist(), "tags": tags,
                          "soft": z["soft"].astype(bool).tolist(), "intercept": round(float(z["intercept"]), 3),
                          "contrib": _r(z["contrib"][sub], 3), "cell": z["cell"][sub].astype(int).tolist()})
        (SITE_DATA / "probe.json").write_text(json.dumps(probe))


def _pos_rate(name: str) -> float | None:
    """Share of positives for an AUC-scored binary dataset, from the local cache only (never downloads)."""
    spec = REGISTRY[name]
    if metric_of(name) != "auc" or not (DATA_HOME / "processed" / f"{name}_{spec.max_n}.npz").exists():
        return None
    y = load(name).y
    return round(float((y == y.max()).mean()), 4)


def helix_scene(results_dir: Path):
    """3-D scene: two interleaved noisy helices (arrays from the illustrations run)."""
    p = results_dir / "arrays" / "illus_helix.npz"
    if not p.exists():
        return
    z = np.load(p)
    scene = {"points": _r(z["X"], 3), "y": z["y"].astype(int).tolist(), "p_scf": _r(z["p_scf"], 3),
             "p_linear": _r(z["p_linear"], 3), "acc_scf": float(z["acc_scf"]), "acc_linear": float(z["acc_linear"]),
             "layers": {str(t): lab.astype(int).tolist() for t, lab in zip(z["tags"], z["layers"], strict=True)},
             "layer_acc": {str(t): float(a) for t, a in zip(z["tags"], z["layer_acc"], strict=True)}}
    if "layer_purity" in z.files:
        scene["layer_purity"] = {str(t): float(a) for t, a in zip(z["tags"], z["layer_purity"], strict=True)}
        scene["layer_cells"] = {str(t): int(a) for t, a in zip(z["tags"], z["layer_cells"], strict=True)}
        scene["stack_mass"] = {str(t): round(float(a), 3) for t, a in zip(z["stack_tags"], z["stack_mass"], strict=True)}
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
        L.append(f"{name}: {json.dumps(report_v6.unsign_zero(str(val)))}")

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
        cmd("NRanked", len(out["ranks"]))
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
        sk = out["mean"][["scf_l2", "kmeans_l2", "linear_l2"]].dropna()
        cmd("NStackBeatsKmeans", int((sk["scf_l2"] > sk["kmeans_l2"] + 0.001).sum()))
        cmd("NStackKmeansDatasets", len(sk))
        cmd("StackOverKmeans", f'{100 * (sk["scf_l2"] - sk["kmeans_l2"]).mean():.1f}')
        cmd("NCodeBeatsLinear", int((sk["scf_l2"] > sk["linear_l2"] + 0.001).sum()))
    if "wilcoxon" in out:
        for _, r in out["wilcoxon"].iterrows():
            mkey = mk(r["method"])
            cmd(f"WP{mkey}", f"{r['p_holm']:.2g}")
            cmd(f"WL{mkey}", f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}")
    if "mean" in out:  # like-for-like pairs: random centres vs learned bank, and vs the Gaussian kernel
        from scipy.stats import binomtest, wilcoxon

        mt = out["mean"]
        # the planned comparisons for RTC form one family, Holm-corrected together (setup.qmd, Statistics)
        planned = PLANNED_PAIRS
        raw_p, raw_sign, rows = {}, {}, []
        for a, b in planned:
            if a in mt and b in mt and mt[[a, b]].notna().all(axis=1).sum() >= 5:
                pr = mt[[a, b]].dropna()
                d = pr[a] - pr[b]
                key = f"Pair{mk(a)}Vs{mk(b)}"
                cmd(f"{key}N", len(pr))
                cmd(f"{key}Wins", int((d > 1e-12).sum()))
                cmd(f"{key}WL", f"{int((d > 1e-12).sum())}/{int((d.abs() <= 1e-12).sum())}/{int((d < -1e-12).sum())}")
                cmd(f"{key}Diff", f"{100 * d.mean():+.1f}")
                cmd(f"{key}Median", f"{100 * d.median():+.1f}")
                cmd(f"{key}Losses", int((d < -1e-12).sum()))
                raw_p[key] = float(wilcoxon(pr[a], pr[b], zero_method="zsplit").pvalue)
                w, lo = int((d > 1e-12).sum()), int((d < -1e-12).sum())
                raw_sign[key] = float(binomtest(w, w + lo).pvalue) if w + lo else 1.0
                ch = d[d.abs() > 1e-12]  # the projection leaves sets with d <= 64 unchanged: report the rest too
                cmd(f"{key}NChanged", len(ch))
                cmd(f"{key}DiffChanged", f"{100 * ch.mean():+.1f}" if len(ch) else "+0.0")
                rows.append((a, b, key, f"{int((d > 1e-12).sum())}/{int((d.abs() <= 1e-12).sum())}/{int((d < -1e-12).sum())}",
                             f"{100 * d.mean():+.1f}"))
        hp, hs = stats.holm(raw_p), stats.holm(raw_sign)
        for key, p in hp.items():
            cmd(f"{key}P", f"{p:.2g}")
            cmd(f"{key}SignP", f"{hs[key]:.2g}")
        cmd("NPlanned", len(raw_p))
        # context, not part of the planned family (no tests): where the foundation models stand, on the sets they ran
        for a, b in (("tabicl", "rsc_l2"), ("tabicl", "catboost"), ("tabicl", "realmlp"), ("tabicl", "tabm"),
                     ("tabpfn", "rsc_l2"), ("tabpfn", "catboost")):
            if a in mt and b in mt and mt[[a, b]].notna().all(axis=1).sum() >= 5:
                d = (mt[a] - mt[b]).dropna()
                key = f"Ctx{mk(a)}Vs{mk(b)}"
                cmd(f"{key}N", len(d))
                cmd(f"{key}Wins", int((d > 1e-12).sum()))
                cmd(f"{key}WL", f"{int((d > 1e-12).sum())}/{int((d.abs() <= 1e-12).sum())}/{int((d < -1e-12).sum())}")
    if out.get("gap_omitted"):
        cmd("GapOmitted", ", ".join(DS_PRETTY.get(d, d) for d in out["gap_omitted"]))
    if "wilcoxon_rsc" in out:  # the same tests from the side of RTC-local (prefix WRtc)
        for _, r in out["wilcoxon_rsc"].iterrows():
            mkey = mk(r["method"])
            cmd(f"WRtcP{mkey}", f"{r['p_holm']:.2g}")
            cmd(f"WRtcL{mkey}", f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}")
            cmd(f"WRtcDiff{mkey}", f"{100 * r['mean_diff']:+.1f}")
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
        cmd("NAblDatasets", len(D))
        if "mean" in out:  # a stack of hard partitions only vs one 512-cell k-means: separates stacking from graded codes
            hard = (D["hard-only"] + full).dropna()
            km = out["mean"]["kmeans_l2"].reindex(hard.index).dropna()
            cmd("NHardBeatsKmeans", int((hard.loc[km.index] > km + 0.001).sum()))
            cmd("NHardKmeansDatasets", len(km))
            cmd("HardOverKmeans", f"{100 * (hard.loc[km.index] - km).mean():.1f}")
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
    if "winners" in out:
        win, kind = out["winners"], out["winner_kind"]
        cmd("NBusiness", sum(is_business(d) for d in win.index))
        cmd("NScience", sum(not is_business(d) for d in win.index))
        cmd("NHardScience", sum(not is_business(d) and REGISTRY[d].difficulty == "hard" for d in win.index))
        cmd("NEasy", sum(REGISTRY[d].difficulty == "easy" for d in win.index))
        large = [d for d in win.index if REGISTRY[d].max_n == LARGE_N]
        cmd("NLarge", len(large))
        cmd("LargeRows", f"{LARGE_N:,}")
        for m in MAIN_METHODS:
            cmd("Wins" + mk(m), int((win == m).sum()))
        for k in sorted(set(KIND.values())):
            cmd("WinsKind" + mk(k.replace(" ", "_")), int((kind == k).sum()))
            cmd("WinsKindBusiness" + mk(k.replace(" ", "_")), int(((kind == k) & win.index.map(is_business)).sum()))
            # which datasets, so prose can name them instead of hard-coding the list
            cmd("WinsKindSets" + mk(k.replace(" ", "_")), ", ".join(DS_PRETTY.get(d, d) for d in win.index[kind == k]) or "none")
        for d, m in win.items():
            cmd("Winner" + mk(d), PRETTY[m])
            if "mean" in out and pd.notna(out["mean"].loc[d].get(m)):
                v = out["mean"].loc[d, m]
                cmd("WinnerScore" + mk(d), pct(v) if REGISTRY[d].task == "classification" else f"{v:.3f}")
        R = out["ranks_by_dataset"]
        bus = [d for d in R.index if is_business(d)]
        for m in R.columns:
            cmd("BusRank" + mk(m), f"{R.loc[bus, m].mean():.1f}")
    cmd("SvmMaxN", f"{SVM_MAX_N:,}")
    from .methods import TABICL_MAX_FEATURES, TABPFN_MAX_CLASSES, TABPFN_MAX_FEATURES, TABPFN_MAX_N
    cmd("TabpfnMaxN", f"{TABPFN_MAX_N:,}")
    cmd("TabpfnMaxClasses", TABPFN_MAX_CLASSES)
    cmd("TabpfnMaxFeatures", TABPFN_MAX_FEATURES)
    cmd("TabiclMaxFeatures", TABICL_MAX_FEATURES)
    # positive rates of the imbalanced business sets (student guide), from the local cache only
    for d in REGISTRY:
        pr = _pos_rate(d)
        if pr is not None:
            cmd("PosRate" + mk(d), f"{100 * pr:.1f}")
            cmd("AlwaysNo" + mk(d), f"{100 * (1 - pr):.0f}")
    # the build-up on the spirals (coarse-first stack): accuracy before and after the biggest jump
    tp = results_dir / "arrays" / "toy_spirals.npz"
    if tp.exists():
        z = np.load(tp, allow_pickle=True)
        ca, tg = np.asarray(z["cum_acc"], float), [str(t) for t in z["tags"]]
        j = int(np.argmax(np.diff(ca))) + 1
        cmd("AnatFirstAcc", f"{100 * ca[0]:.0f}")
        cmd("AnatBeforeJumpAcc", f"{100 * ca[j - 1]:.0f}")
        cmd("AnatAfterJumpAcc", f"{100 * ca[j]:.1f}")
        cmd("AnatNBeforeJump", j)
        cmd("AnatJumpFamily", tg[j].split(":")[0])
    if "combine" in out:
        D, raw = out["combine"], out["combine_raw"]
        cmd("NCombDatasets", len(D))
        for c in D.columns:
            cmd("Comb" + mk(c), f"{100 * D[c].mean():+.1f}")
            cmd("CombWins" + mk(c), int((D[c] > 0.001).sum()))
            for d, v in raw[c].items():
                cmd(f"CombRaw{mk(c)}{mk(d)}", pct(v) if REGISTRY[d].task == "classification" and metric_of(d) == "accuracy"
                    else f"{v:.3f}")
    if "random" in out:
        D, raw = out["random"], out["random_raw"]
        cmd("NRandDatasets", len(D))
        for c in D.columns:
            cmd("Rand" + mk(c), f"{100 * D[c].mean():+.1f}")
            cmd("RandWins" + mk(c), int((D[c] > 0.001).sum()))
            for d, v in raw[c].items():
                cmd(f"RandRaw{mk(c)}{mk(d)}", pct(v) if REGISTRY[d].task == "classification" and metric_of(d) == "accuracy"
                    else f"{v:.3f}")
        if {"random-tri", "kmeans-tri"} <= set(raw.columns):
            dt = raw["random-tri"] - raw["kmeans-tri"]
            cmd("RandTriVsLearned", f"{100 * dt.mean():+.1f}")
            cmd("RandWinsTriVsLearned", int((dt > 0.001).sum()))
        if {"random-tri", "scf"} <= set(raw.columns):
            ds = raw["random-tri"] - raw["scf"]
            cmd("RandTriOverScf", f"{100 * ds.mean():+.1f}")
            cmd("RandWinsTriOverScf", int((ds > 0.001).sum()))
    if "random_curve_median" in out:
        for (fam, M), v in out["random_curve_median"].items():
            cmd(f"RandCurve{mk(fam)}M{mk(str(int(M)))}", f"{100 * v:.0f}")
    if "toy_acc" in out and out["toy_acc"] is not None:
        for (t, m), v in out["toy_acc"].items():
            cmd("Toy" + mk(t + "_" + m), pct(v))
    if "pareto_time" in out:
        for m, v in out["pareto_time"].items():
            cmd("Time" + mk(m), f"{v:.0f}")
        cmd("TimeScfFeat", f"{out['scf_feat_sec']:.0f}")
        cmd("TimeScfHead", f"{out['scf_head_sec']:.0f}")
    v3_numbers(out, cmd, pct)
    v4_numbers(out, cmd, pct)
    v5_numbers(out, cmd, pct)
    report_v6.v6_numbers(out, cmd)
    report_v6.posthoc_numbers(out, cmd)
    report_v6.protocol_facts(results_dir, cmd)
    kc = results_dir / "arrays" / "illus_kernel_check.npz"
    if kc.exists():  # the kernel identity checked numerically (Proposition 1)
        z = np.load(kc)
        cmd("KCheckParts", str(int(z["n_partitions"])))
        cmd("KCheckCols", str(int(z["n_cols"])))
        cmd("KCheckDiff", f"{float(z['max_abs_diff']):.1e}")
    probe = results_dir / "arrays" / "illus_probe.npz"
    if probe.exists():
        z = np.load(probe)
        cmd("ProbeAccRaw", pct(float(z["acc_raw"])))
        cmd("ProbeAccCode", pct(float(z["acc_code"])))
        cmd("ProbeCols", int(z["n_cols"]))
    tri = results_dir / "arrays" / "illus_triangle.npz"
    if tri.exists():  # the student guide's one-dimensional triangle-code example
        z = np.load(tri)
        cmd("TriLineK", int(z["k"]))
        cmd("TriLineRTwoHard", f"{float(z['r2_hard']):.2f}")
        cmd("TriLineRTwoTri", f"{float(z['r2_tri']):.2f}")
        cmd("TriLineZeroPct", f"{100 * float(z['zero_frac']):.0f}")
    VARS.parent.mkdir(parents=True, exist_ok=True)
    VARS.write_text("\n".join(L) + "\n")


def datasets_table():
    from .data import load

    tex = [r"\begin{tabular}{llrrrl}", r"\toprule",
           r"Dataset & Score & $n$ & $d$ & $C$ & Source \\"]
    md = ["| Dataset | Score | $n$ | $d$ | $C$ | Source |", "|:--|:--|--:|--:|--:|:--|"]
    heads = {("science", "classification"): "Classification", ("science", "regression"): "Regression",
             ("business", None): "Business and finance"}
    for key, names in blocks(list(REGISTRY)):
        tex += [r"\midrule", r"\multicolumn{6}{@{}l}{\emph{%s}} \\" % heads[key]]
        md.append(f"| ***{heads[key]}*** | | | | | |")
        for name in names:
            spec = REGISTRY[name]
            if not (DATA_HOME / "processed" / f"{name}_{spec.max_n}.npz").exists():
                continue  # the report never downloads: list only datasets this machine has cached
            ds = load(name)
            capped = bool(spec.max_n and ds.meta["n"] >= spec.max_n)
            easy = spec.difficulty == "easy"
            n_classes = ds.n_classes if ds.n_classes else "--"
            score = METRIC_TAG[metric_of(spec)]
            tex.append(f"{DS_SHORT[name]}{'$^\\dagger$' if easy else ''} & {score} & "
                       f"{ds.meta['n']:,}{'$^\\ast$' if capped else ''} & {ds.meta['d']} & {n_classes} & "
                       f"{spec.source} \\citep{{{spec.citation}}} \\\\".replace(",", "{,}", 1 if ds.meta["n"] >= 1000 else 0))
            md.append(f"| {DS_SHORT[name]}{'†' if easy else ''} | {score} | {ds.meta['n']:,}{'\\*' if capped else ''} | "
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
        df, df_narrow = report_v6.split_wide(pd.DataFrame(bench))  # v6 rows replace the v5 rows they reran
        usual = report_v6.usual_seeds(df)  # from the full rows: df_narrow holds only the v5 rows a rerun replaced
        df, df_narrow = report_v6.complete_seeds(df, usual), report_v6.complete_seeds(df_narrow, usual)
        benchmark_tables(df, out)
        fig_benchmark(out["mean"], out["std"], out)
        fig_cd(out["mean"], out)
        fig_planned(out["mean"], out)
        fig_pareto(df, out["mean"], out)
        fig_attribution(df, out)
        fig_winners(out["mean"], out)
        tab = out["mean"].loc[:, out["mean"].notna().all()]  # methods missing somewhere are compared separately
        out["wilcoxon"] = stats.wilcoxon_vs(tab, "scf_local_l2")
        if "rsc_local_l2" in tab:
            out["wilcoxon_rsc"] = stats.wilcoxon_vs(tab, "rsc_local_l2")
        out["wilcoxon"].to_csv(results_dir / "wilcoxon_scf_local.csv", index=False)
        out["mean"].to_csv(results_dir / "benchmark_mean.csv")
        out["std"].to_csv(results_dir / "benchmark_std.csv")
        df.drop(columns=["attribution", "family_seconds"], errors="ignore").to_csv(results_dir / "benchmark_rows.csv", index=False)
        v6_benchmark(df, df_narrow, out, results_dir)
    fig_toy(results_dir, load_rows(results_dir, "toy"), out)
    fig_hero(results_dir, load_rows(results_dir, "toy"))
    fig_ablation(load_rows(results_dir, "ablation"), out)
    fig_scaling(load_rows(results_dir, "scaling"), out, load_rows(results_dir, "ablation"))
    fig_label_eff(load_rows(results_dir, "label_efficiency"), out)
    fig_sparsity(load_rows(results_dir, "sparsity"), out)
    fig_combine_random(load_rows(results_dir, "combine"), load_rows(results_dir, "random_partitions"), out)
    fig_random_curves(out)
    fig_random_kernel(results_dir, out)
    fig_probe(results_dir)
    fig_triangle(results_dir)
    fig_centre_law()
    fig_views()
    fig_staircase()
    fig_splits()
    v3_results(results_dir, out)
    v4_results(results_dir, out)
    v5_results(results_dir, out)
    report_v6.simulation(load_rows(results_dir, "simulation"), TAB, out)
    report_v6.fig_alpha(out, save)
    report_v6.kernel_bias(load_rows(results_dir, "kernel_bias"), out, save)
    numbers_yml(out, results_dir)
    datasets_table()
    site_data(out, results_dir)
    summary = {}
    if "mean" in out:
        summary["benchmark_mean"] = {d: {m: (None if pd.isna(v) else round(float(v), 4)) for m, v in r.items()}
                                     for d, r in out["mean"].iterrows()}
        summary["ranks"] = {m: round(float(v), 3) for m, v in out["ranks"].items()}
    if bench:
        # the committed reference holds v5-protocol numbers; verify compares like with like, so record the v5 rows'
        # means too (the wide rows that replace them in the paper use a different grid and would not match)
        rows = pd.DataFrame(bench)
        v5 = rows[rows["grid"] != "wide"] if "grid" in rows else rows
        m5 = v5.groupby(["dataset", "method"])["score"].mean().unstack()
        summary["benchmark_mean_v5"] = {d: {m: (None if pd.isna(v) else round(float(v), 4)) for m, v in r.items()}
                                        for d, r in m5.iterrows()}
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
    now = new.get("benchmark_mean_v5", new.get("benchmark_mean", {}))  # v5 protocol, as the reference was made
    for d, row in ref.get("benchmark_mean", {}).items():
        for m, v in row.items():
            w = now.get(d, {}).get(m)
            if v is None or w is None:
                continue
            if abs(v - w) > tol:
                bad.append((d, m, v, w))
    for d, m, v, w in bad:
        print(f"[cbc] MISMATCH {d:15s} {m:14s} reference={v:.4f} now={w:.4f}")
    print(f"[cbc] verify: {'OK' if not bad else f'{len(bad)} mismatches'} (tolerance {tol})")
    return not bad
