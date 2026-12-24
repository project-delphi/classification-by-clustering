"""v6 (review round) reporting: what the reviews asked of the evidence.

* the wide protocol replaces the v5 rows of every method it reran (the v5 rows stay for a grid-sensitivity table);
* the planned comparisons as a confirmatory family on the 22 datasets no exploratory study touched, with
  Hodges-Lehmann intervals, sign and Wilcoxon tests (Holm), and the 30-dataset family as "planned after exploration";
* Bayesian signed-rank and random-effects summaries, wins beyond two seed-level standard errors, sensitivity to the
  grid and to three sets whose random split ignores time or groups;
* grid-edge rates, calibration (log-loss, Brier, ECE), seed standard deviations;
* the landmarks study's centre-law (q^alpha) and whitened-triangle arms, its held-out check, and the simulation.

Kept apart from report.py so the v1-v5 report code stays as it was; ``report.build_report`` calls in here.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.stats import wilcoxon

from . import stats, style
from .data import REGISTRY
from .heads import C_GRID, RIDGE_GRID, WIDE_C_GRID, WIDE_RIDGE_GRID
from .methods import PRETTY

# the eight datasets of the exploratory studies (soft_random, soft_activation, landmarks, random partitions)
EXPLORATION = ["phoneme", "letter", "covertype", "higgs", "kin8nm", "california", "credit_default", "cas_reserving"]
# sets whose random train/test split ignores time or groups (Dow Jones: weeks; loss reserving: accident years and
# companies; airlines: dates) -- the sensitivity analysis drops them
SPLIT_SENSITIVE = ["dow_jones", "cas_reserving", "airlines"]
# methods run at their published defaults (every other method is grid-searched on the inner split)
DEFAULT_PROTOCOL = {"realmlp", "tabm", "catboost", "tabpfn", "tabicl"}
ROPE = 0.5  # points of the primary metric: the region of practical equivalence of the Bayesian signed-rank test
SHORT = {"rsc_l2": "RTC", "kmtri_l2": "LTC", "scf_l2": "SCF", "rsc_local_l2": "RTC-local", "scf_local_l2": "SCF-local",
         "nystrom_l2": "Nyström", "linear_pca_l2": "Linear (PCA)", "linear_l2": "Linear", "rff_l2": "RFF",
         "rsc_l2_std": "RTC (col. std.)", "rsc_l2_fro": "RTC (block norm)", "kmtri_l2_std": "LTC (col. std.)",
         "kmtri_l2_fro": "LTC (block norm)", "tabpfn": "TabPFN v2", "tabicl": "TabICL", "hgb": "Grad. boosting",
         "catboost": "CatBoost", "realmlp": "RealMLP", "tabm": "TabM", "scf_raw_l2": "SCF + raw",
         "kmeans_l2": "k-means (512)", "rf": "Random forest", "mlp": "MLP", "svm_rbf": "RBF SVM", "knn": "kNN"}
WIDE_METHODS = ["rsc_l2", "rsc_local_l2", "kmtri_l2", "scf_l2", "scf_raw_l2", "scf_local_l2", "linear_l2",
                "linear_pca_l2", "kmeans_l2", "rff_l2", "nystrom_l2"]
KERNEL = {"rff_l2", "nystrom_l2"}
# pca_dim of every config: Nystrom works in the clustering space (standardised, PCA to this many dims when wider),
# so its first-protocol bandwidth grid {1/4, 1, 4} / d used that d; RFF works on the raw inputs
PCA_DIM = 64


def _fmt_p(p: float) -> str:
    """Two significant figures, trailing zeros kept (0.010, not 0.01), so p-values read at a common precision."""
    return f"{p:#.2g}" if p >= 1e-4 else f"{p:.0e}"


def verdict(s: dict, a: str = "first", b: str = "second") -> str:
    """The pre-registered reading of one planned comparison (reviews/analysis_plan.md): a difference iff the Holm sign
    p < 0.05 and the Hodges-Lehmann estimate points the same way; practical equivalence iff P(equivalent) >= 0.95 and
    the 95% HL interval lies inside [-0.5, +0.5]; otherwise neither is shown."""
    if s["p_sign_holm"] < 0.05 and s["hl"] != 0 and (s["hl"] > 0) == (s["w"] > s["l"]):
        return f"{SHORT.get(a, a)} better" if s["hl"] > 0 else f"{SHORT.get(b, b)} better"
    if s["bayes"]["rope"] >= 0.95 and -ROPE <= s["hl_lo"] and s["hl_hi"] <= ROPE:
        return "practically equivalent"
    return "no difference shown"


def flips_to_lose(fam: dict, row: tuple[str, str]) -> int:
    """How many datasets would have to change sides before this comparison lost its verdict, with the rest of the family
    held fixed. It describes how close a verdict is to the line; it is not a test and enters no decision."""
    lead, other = sorted((fam[row]["w"], fam[row]["l"]), reverse=True)
    raw = {q: s["p_sign"] for q, s in fam.items()}
    for k in range(lead + 1):
        raw[row] = stats.sign_test(np.repeat([1.0, -1.0], [lead - k, other + k]))
        if stats.holm(raw)[row] >= 0.05:
            return k
    return lead


def _write(name: str, tex: list[str], md: list[str], tab_dir):
    tab_dir.mkdir(parents=True, exist_ok=True)
    (tab_dir / f"{name}.tex").write_text("\n".join(tex) + "\n")
    (tab_dir / f"{name}.md").write_text("\n".join(md) + "\n")


def _and(names: list[str]) -> str:
    """'A', 'A and B', 'A, B and C'; 'none' for an empty list."""
    return "none" if not names else names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def unsign_zero(text: str) -> str:
    """'+0.0' and '-0.0' (a difference that rounds to zero) lose their sign."""
    return re.sub(r"(?<![\w.])[+-](0\.0+)(?!\d)", r"\1", text)


def tex_minus(c: str) -> str:
    """A signed number in a LaTeX text cell gets a minus, not a hyphen."""
    return re.sub(r"(?<![\w$\\{.-])-(?=\d)", "$-$", c)


def _md(c: str) -> str:
    """A LaTeX cell as Markdown: math stays in $...$ (MathJax renders it), text-mode macros become characters."""
    for a, b in ((r'\"o', "ö"), (r"\%", "%"), (r"\,", " "), ("--", "–"), (r"$^\dagger$", "†")):
        c = c.replace(a, b)
    return c


def _table(name, header, rows, align, tab_dir):
    """A booktabs tabular (PDF) and a pipe table (HTML) from the same cells."""
    tex = [r"\begin{tabular}{@{}" + align + "@{}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    md = ["| " + " | ".join(_md(h) for h in header) + " |",
          "|" + "|".join(":--" if a == "l" else ":-:" for a in align) + "|"]
    for r in rows:
        if r == "mid":
            tex.append(r"\midrule")
            continue
        r = [unsign_zero(c) for c in r]
        tex.append(" & ".join(tex_minus(c) for c in r) + r" \\")
        md.append("| " + " | ".join(_md(c) for c in r) + " |")
    tex += [r"\bottomrule", r"\end{tabular}"]
    _write(name, tex, md, tab_dir)


# ------------------------------------------------------------------------------------------- wide substitution


def split_wide(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(rows the report uses, v5 rows the wide protocol replaced). A (dataset, seed, method) rerun under the wide
    protocol uses the wide row; methods the wide parts did not rerun keep their v5 rows."""
    if "grid" not in df:
        return df, df.iloc[0:0]
    wide = df["grid"] == "wide"
    keys = set(zip(df.loc[wide, "dataset"], df.loc[wide, "seed"], df.loc[wide, "method"]))
    k = pd.Series(list(zip(df["dataset"], df["seed"], df["method"])), index=df.index)
    replaced = (~wide) & k.isin(keys)
    return df[~replaced].copy(), df[replaced].copy()


# ------------------------------------------------------------------------------------------------ pair statistics


def pair_stats(mean: pd.DataFrame, seeds: pd.DataFrame | None, a: str, b: str, datasets) -> dict | None:
    """Everything the tables report for 'a vs b' on ``datasets``; differences in points (x100)."""
    cols = [c for c in (a, b) if c in mean]
    if len(cols) < 2:
        return None
    pr = mean.loc[[d for d in datasets if d in mean.index], [a, b]].dropna()
    if len(pr) < 5:
        return None
    d = 100 * (pr[a] - pr[b])
    w, t, lo = int((d > 1e-9).sum()), int((d.abs() <= 1e-9).sum()), int((d < -1e-9).sum())
    # zeros split between the two signs, as in v1-v5 (the PCA leaves sets with d <= 64 unchanged: many exact ties)
    p_w = float(wilcoxon(d, zero_method="zsplit").pvalue) if (d.abs() > 1e-9).any() else 1.0
    hl, hl_lo, hl_hi = stats.hodges_lehmann(d.to_numpy())
    out = {"n": len(d), "w": w, "t": t, "l": lo, "wtl": f"{w}/{t}/{lo}", "mean": float(d.mean()),
           "median": float(d.median()), "hl": hl, "hl_lo": hl_lo, "hl_hi": hl_hi, "p_wilcoxon": p_w,
           "p_sign": stats.sign_test(d.to_numpy()), "bayes": stats.bayes_signed_rank(d.to_numpy(), ROPE), "d": d}
    if seeds is not None and {a, b} <= set(seeds.columns):
        sd = 100 * (seeds[a] - seeds[b])
        g = sd.groupby(level="dataset")
        se = (g.std() / np.sqrt(g.count())).reindex(d.index)
        ns = g.count().reindex(d.index)
        se = se.where(ns > 1)
        ok = se.notna()
        if ok.sum() >= 5:
            re = stats.random_effects(d[ok].to_numpy(), se[ok].to_numpy())
            out["re"] = re
            out["beyond_2se"] = (int((d[ok] > 2 * se[ok]).sum()), int((d[ok] < -2 * se[ok]).sum()))
        out["se"] = se
    return out


def _hl_cell(s: dict) -> str:
    return f"{s['hl']:+.2f} [{s['hl_lo']:+.2f}, {s['hl_hi']:+.2f}]"


def planned_family(mean, seeds, pairs, datasets) -> dict:
    """One family of planned comparisons on ``datasets``: Holm over the pairs, for the sign and the Wilcoxon test."""
    res = {}
    for a, b in pairs:
        s = pair_stats(mean, seeds, a, b, datasets)
        if s is not None:
            res[(a, b)] = s
    if res:
        hw = stats.holm({k: v["p_wilcoxon"] for k, v in res.items()})
        hs = stats.holm({k: v["p_sign"] for k, v in res.items()})
        for k in res:
            res[k]["p_wilcoxon_holm"], res[k]["p_sign_holm"] = hw[k], hs[k]
    return res


def planned_tables(fam_ho: dict, fam_all: dict, fam_narrow: dict, fam_sens: dict, what: dict, tab_dir):
    """tbl-planned (held-out, confirmatory), and the appendix tables: all 30, Bayesian / random effects, sensitivity."""
    head = ["Comparison", "What differs", "W/T/L", r"HL median [95\% CI]", r"Sign $p$", r"Wilcoxon $p$"]

    def rows(fam):
        return [[f"{SHORT[a]} vs {SHORT[b]}", what.get((a, b), ""), s["wtl"], _hl_cell(s), _fmt_p(s["p_sign_holm"]),
                 _fmt_p(s["p_wilcoxon_holm"])] for (a, b), s in fam.items()]

    _table("planned", head, rows(fam_ho), "llcccc", tab_dir)
    _table("planned_all", head, rows(fam_all), "llcccc", tab_dir)
    brows = []
    for (a, b), s in fam_ho.items():
        sa = fam_all.get((a, b))
        bz, ba = s["bayes"], (sa or {}).get("bayes")
        re = (sa or {}).get("re")
        b2 = (sa or {}).get("beyond_2se")
        brows.append([f"{SHORT[a]} vs {SHORT[b]}",
                      f"{bz['better']:.2f} / {bz['rope']:.2f} / {bz['worse']:.2f}",
                      f"{ba['better']:.2f} / {ba['rope']:.2f} / {ba['worse']:.2f}" if ba else "--",
                      f"{re['mu']:+.2f} [{re['lo']:+.2f}, {re['hi']:+.2f}]" if re else "--",
                      f"{re['tau']:.2f}" if re else "--",
                      f"{b2[0]} / {b2[1]}" if b2 else "--"])
    _table("planned_bayes", ["Comparison", "P(better / equiv. / worse), held out", "the same, all sets",
                             r"Random effects $\mu$ [95\% CI]",
                             r"$\tau$", r"Beyond 2 SE (W / L)"], brows, "lccccc", tab_dir)
    srows = []
    for a, b in fam_ho:
        cells = [f"{SHORT[a]} vs {SHORT[b]}"]
        for fam in (fam_narrow, fam_sens):
            x = fam.get((a, b))
            cells += [x["wtl"], _hl_cell(x), _fmt_p(x["p_sign_holm"])] if x else ["--"] * 3
        srows.append(cells)
    _table("planned_sens", ["Comparison", "W/T/L", r"HL [95\% CI]", r"Sign $p$", "W/T/L", r"HL [95\% CI]", r"Sign $p$"],
           srows, "lcccccc", tab_dir)


STAGES = (("narrow", "First"), ("tol4", "Wider grids"), ("final", "Final"))


def protocol_decomposition(df: pd.DataFrame, df_narrow: pd.DataFrame, pairs, tab_dir, out: dict, archive: Path):
    """Each planned comparison through the three protocol stages (pre-registered in reviews/analysis_plan.md):
    v5 (narrow grids; lbfgs at scikit-learn's default tolerance 1e-4, at most 500 iterations) -> the wide grids at
    tolerance 1e-4 (the archived first run of the wide parts) -> the wide grids run to convergence (final).

    Classification sets only: ridge fits are exact at every stage, so regression changes with the grid alone. Only
    the sets with results at all three stages are used (the first wide run was stopped before it covered every
    set), and the table says how many. Descriptive: no corrections, no decision rule.

    ``archive`` is <results_dir>/archive/v6_tol1e-4/benchmark. Without it (a smoke run, a fresh clone without the
    archive) the decomposition is skipped with a warning, and the Proto* variables are not written."""
    rows = []
    for f in sorted(archive.glob("*.json")):
        d = json.loads(f.read_text())
        if d.get("status") == "ok":
            rows.extend(d["rows"])
    if not rows or not len(df_narrow):
        print(f"[cbc] protocol decomposition skipped: no archived tol-1e-4 results in {archive}"
              if not rows else "[cbc] protocol decomposition skipped: no narrow-grid rows")
        return
    clf = {d for d in df["dataset"].unique() if REGISTRY[d].task == "classification"}
    meths = sorted({m for p in pairs for m in p} | KERNEL)

    def by_seed(x):
        x = x[x["dataset"].isin(clf) & x["method"].isin(meths)]
        return x.pivot_table(index=["dataset", "seed"], columns="method", values="score")

    wide = df[df.get("grid", pd.Series(index=df.index, dtype=object)) == "wide"]
    S = {"narrow": by_seed(df_narrow), "tol4": by_seed(pd.DataFrame(rows)), "final": by_seed(wide)}
    need = sorted({m for p in pairs for m in p})
    absent = {st: [m for m in need if m not in t] for st, t in S.items()}
    if any(absent.values()):  # a method missing from a whole stage drops its pairs, not the whole decomposition
        print("[cbc] protocol decomposition: methods missing at some stage, their pairs shown as '--':",
              {st: ms for st, ms in absent.items() if ms})
    need = [m for m in need if all(m in t for t in S.values())]
    ok = [set(t.dropna(subset=need).index) for t in S.values()]
    common = set.intersection(*ok)
    # a set counts only if every seed of its final results is there at all three stages (same seeds, same means)
    final_seeds = {d: set(g) for d, g in S["final"].index.to_frame(index=False).groupby("dataset")["seed"]}
    sets = sorted(d for d in final_seeds if {(d, sd) for sd in final_seeds[d]} <= common)
    if len(sets) < 5:
        print(f"[cbc] protocol decomposition skipped: only {len(sets)} classification sets complete at all stages")
        return
    keys = {(d, sd) for d in sets for sd in final_seeds[d]}  # each stage averages exactly the final stage's seeds
    T = {st: t.loc[[k for k in t.index if k in keys]].groupby(level="dataset").mean() for st, t in S.items()}
    fam = {st: {(a, b): pair_stats(T[st], None, a, b, sets) if a in need and b in need else None for a, b in pairs}
           for st, _ in STAGES}
    out["proto"] = {"sets": sets, "fam": fam,
                    "n_heldout": sum(d not in EXPLORATION for d in sets),
                    "gain": {m: (100 * (T["tol4"].loc[sets, m] - T["narrow"].loc[sets, m]).mean(),
                                 100 * (T["final"].loc[sets, m] - T["tol4"].loc[sets, m]).mean())
                             for m in meths if all(m in t for t in T.values())
                             and all(t.loc[sets, m].notna().all() for t in T.values())}}
    head = ["Comparison"] + [f"{lab}: {c}" for _, lab in STAGES for c in ("W/T/L", "HL")]
    body = []
    for a, b in pairs:
        cells = [f"{SHORT[a]} vs {SHORT[b]}"]
        for st, _ in STAGES:
            x = fam[st][(a, b)]
            cells += [x["wtl"], f"{x['hl']:+.2f}"] if x else ["--", "--"]
        body.append(cells)
    _table("protocol", head, body, "l" + "cc" * len(STAGES), tab_dir)
    g = out["proto"]["gain"]
    order = sorted(g, key=lambda m: -(g[m][0] + g[m][1]))
    _table("protocol_gains", ["Method", "Wider grids", "Convergence", "Both"],
           [[SHORT.get(m, m), f"{g[m][0]:+.2f}", f"{g[m][1]:+.2f}", f"{g[m][0] + g[m][1]:+.2f}"] for m in order],
           "lccc", tab_dir)


def convergence_audit(df: pd.DataFrame, out: dict, archive: Path):
    """Every L2 logistic fit of the wide benchmark parts: iterations against the limit, the final refit's and (where
    recorded) the validation path's. Fits finished under the 5,000 limit before the path audit existed are counted
    separately (Amendment 1 of the analysis plan), and so are the archived results that the raised limit replaced:
    their final fits that stopped at the old limit, across every experiment (``archive`` is
    <results_dir>/archive/v6_cap5000)."""
    old = [r for f in sorted(archive.glob("*/*.json")) for r in json.loads(f.read_text()).get("rows", [])
           if r.get("n_iter") is not None and r.get("max_iter") is not None]
    out["conv_old"] = {"files": len(list(archive.glob("*/*.json"))), "fits": len(old),
                       "capped": sum(r["n_iter"] >= r["max_iter"] for r in old),
                       "capped_covertype": sum(r["n_iter"] >= r["max_iter"] and r.get("dataset") == "covertype"
                                               for r in old),
                       "limit": max((r["max_iter"] for r in old), default=0)}
    if "n_iter" not in df or not df["n_iter"].notna().any():  # no wide logistic fits (e.g. a smoke run)
        return
    x = df[df["n_iter"].notna()]
    path = x[x["path_n_capped"].notna()] if "path_n_capped" in x else x.iloc[0:0]
    out["conv"] = {"n": len(x), "at_cap": int((x["n_iter"] >= x["max_iter"]).sum()),
                   "max_iter_seen": int(max(x["n_iter"].max(), path["path_n_iter_max"].max() if len(path) else 0)),
                   "n_path": len(path), "path_capped": int(path["path_n_capped"].sum()) if len(path) else 0,
                   "n_old_cap": len(x) - len(path),  # finished before the path record existed
                   "limit": int(x["max_iter"].max())}


SCALING_PAIRS = (("rsc_l2", "kmtri_l2", "maximum on 5,000 rows (default)"),
                 ("rsc_l2_std", "kmtri_l2_std", "unit standard deviation per column"),
                 ("rsc_l2_fro", "kmtri_l2_fro", "unit mean squared norm per block"))


def scaling_table(mean_all: pd.DataFrame, seeds, heldout, alls, tab_dir, out: dict):
    """RTC vs LTC under three column scalings: does the max-based block scale make the gap?"""
    rows, res = [], {}
    for a, b, what in SCALING_PAIRS:
        cells = [what]
        for key, ds in (("ho", heldout), ("all", alls)):
            s = pair_stats(mean_all, seeds, a, b, ds)
            res[(a, b, key)] = s
            cells += [s["wtl"], _hl_cell(s), _fmt_p(s["p_sign"])] if s else ["--"] * 3
        rows.append(cells)
    out["scaling_ctl"] = res
    _table("scaling_controls", ["Column scaling of both codes", "W/T/L", r"HL [95\% CI]", r"Sign $p$", "W/T/L",
                                r"HL [95\% CI]", r"Sign $p$"], rows, "lcccccc", tab_dir)


# ------------------------------------------------------------------------------------------------ grid edges


def _edge_row(r) -> dict:
    """Where a selected value sits in its grid: penalty 'weak' / 'strong' / None and bandwidth edge True / False."""
    task, wide, m, p = r["task"], r.get("grid") == "wide", r["method"], r["param"]
    clf = task == "classification"
    pen_grid = (WIDE_C_GRID if clf else WIDE_RIDGE_GRID) if wide else (C_GRID if clf else RIDGE_GRID)
    bw = None
    if m in KERNEL:
        g, p = p
        if not wide:
            pen_grid = pen_grid[1:4]
            d = min(r["d"], PCA_DIM) if m == "nystrom_l2" else r["d"]
            gd = g * d  # the first protocol's grid is {1/4, 1, 4} / d, and ``param`` stores gamma itself
            bw = bool(np.isclose(gd, 0.25) or np.isclose(gd, 4.0))
        else:
            gi, ng = r.get("gamma_index"), r.get("n_gammas")
            bw = bool(gi in (0, ng - 1)) if gi is not None and pd.notna(gi) else None
    if not isinstance(p, (int, float)):
        return {"pen": None, "bw": bw}
    lo, hi = np.isclose(p, pen_grid[0]), np.isclose(p, pen_grid[-1])
    # a large C (classification) or a small alpha (ridge) is the weak-penalty end
    weak = hi if clf else lo
    strong = lo if clf else hi
    return {"pen": "weak" if weak else "strong" if strong else None, "bw": bw}


def edge_rates(df_main: pd.DataFrame, df_narrow: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tag, D in (("narrow", df_narrow), ("wide", df_main[df_main.get("grid", pd.Series(index=df_main.index)) == "wide"])):
        for _, r in D[D.method.isin(WIDE_METHODS + ["rsc_l2_std", "rsc_l2_fro", "kmtri_l2_std", "kmtri_l2_fro"])].iterrows():
            e = _edge_row(r)
            rows.append({"grid": tag, "method": r["method"], "weak": e["pen"] == "weak", "strong": e["pen"] == "strong",
                         "bw": bool(e["bw"]) if e["bw"] is not None else False,
                         "any": e["pen"] is not None or bool(e["bw"])})
    if not rows:
        return pd.DataFrame()
    E = pd.DataFrame(rows)
    return E.groupby(["method", "grid"])[["weak", "strong", "bw", "any"]].mean().unstack("grid") * 100


def edges_table(E: pd.DataFrame, tab_dir):
    if E.empty:
        return
    order = [m for m in WIDE_METHODS + ["rsc_l2_std", "rsc_l2_fro", "kmtri_l2_std", "kmtri_l2_fro"] if m in E.index]
    rows = []
    for m in order:
        r = E.loc[m]

        def c(col, g):
            v = r.get((col, g))
            return "--" if v is None or pd.isna(v) else f"{v:.0f}"

        bw = (lambda g: c("bw", g)) if m in KERNEL else (lambda g: "")
        rows.append([SHORT.get(m, m), c("any", "narrow"), c("weak", "narrow"), bw("narrow"),
                     c("any", "wide"), c("weak", "wide"), c("strong", "wide"), bw("wide")])
    _table("edges", ["Method", r"First: any \%", r"weak \%", r"bandw. \%", r"Final: any \%", r"weak \%", r"strong \%",
                     r"bandw. \%"], rows, "lccccccc", tab_dir)


# -------------------------------------------------------------------------------------------------- calibration


CAL_METHODS = ["rsc_l2", "kmtri_l2", "scf_l2", "rsc_local_l2", "nystrom_l2", "rff_l2", "linear_l2", "mlp", "hgb",
               "catboost", "realmlp", "tabm", "tabpfn", "tabicl"]


def calibration(df_main: pd.DataFrame, tab_dir) -> dict:
    """Proper scores on the classification sets: median log-loss, Brier and ECE per method, and RTC vs LTC on each."""
    C = df_main[(df_main.task == "classification") & df_main.method.isin(CAL_METHODS)]
    if C.empty or "log_loss" not in C:
        return {}
    cols = [c for c in ("log_loss", "brier", "ece") if c in C]
    M = C.groupby(["dataset", "method"])[cols].mean()
    out = {"cal": M}
    sets = sorted(M.index.get_level_values(0).unique())
    ll = M["log_loss"].unstack()
    full = [m for m in CAL_METHODS if m in ll and ll[m].notna().sum() >= 0.8 * len(sets)]
    rank = ll[full].dropna().rank(axis=1).mean()
    rows = []
    for m in full:
        sub = M.xs(m, level="method")
        cells = [SHORT.get(m, PRETTY.get(m, m)) + (r"$^\dagger$" if m in DEFAULT_PROTOCOL else ""),
                 str(int(sub["log_loss"].notna().sum()))]
        for c in ("log_loss", "brier", "ece"):
            v = sub[c].dropna() if c in sub else pd.Series(dtype=float)
            cells.append(f"{v.median():.3f}" if len(v) >= 0.8 * len(sets) else "--")
        cells.append(f"{rank.get(m, np.nan):.1f}")
        rows.append(cells)
    _table("calibration", ["Method", "Sets", "Log-loss", "Brier", "ECE", "Mean rank (log-loss)"], rows, "lccccc",
           tab_dir)
    for c in cols:
        W = M[c].unstack()
        if {"rsc_l2", "kmtri_l2"} <= set(W.columns):
            d = (W["kmtri_l2"] - W["rsc_l2"]).dropna()  # positive = RTC has the lower (better) score
            out[f"rtc_ltc_{c}"] = {"n": len(d), "w": int((d > 1e-12).sum()), "l": int((d < -1e-12).sum()),
                                   "p_sign": stats.sign_test(d.to_numpy()), "median": float(d.median())}
    out["n_sets"] = len(sets)
    return out


# ------------------------------------------------------------------------------------------------- seed SDs


SD_METHODS = ["rsc_l2", "kmtri_l2", "nystrom_l2", "scf_l2", "linear_l2"]


def seed_sd_table(df_main: pd.DataFrame, order, tab_dir, ds_short):
    g = df_main[df_main.method.isin(SD_METHODS)].groupby(["dataset", "method"])["score"]
    mean, sd, n = g.mean().unstack(), g.std().unstack(), g.count().unstack()
    P = df_main[df_main.method.isin(["rsc_l2", "kmtri_l2"])].pivot_table(index=["dataset", "seed"], columns="method",
                                                                         values="score")
    rows = []
    for d in order:
        if d not in mean.index:
            continue
        cells = [ds_short[d], str(int(n.loc[d].max()))]
        for m in SD_METHODS:
            v, s = mean.loc[d].get(m), sd.loc[d].get(m)
            cells.append("--" if pd.isna(v) else f"{100 * v:.1f} ({100 * s:.1f})" if pd.notna(s) else f"{100 * v:.1f}")
        if d in P.index.get_level_values(0) and {"rsc_l2", "kmtri_l2"} <= set(P.columns):
            x = 100 * (P.loc[d, "rsc_l2"] - P.loc[d, "kmtri_l2"]).dropna()
            cells.append(f"{x.mean():+.1f} ({x.std() / np.sqrt(len(x)):.1f})" if len(x) > 1 else f"{x.mean():+.1f}")
        else:
            cells.append("--")
        rows.append(cells)
    _table("benchmark_sd", ["Dataset", "Seeds"] + [SHORT[m] for m in SD_METHODS] + ["RTC $-$ LTC (SE)"], rows,
           "lc" + "c" * (len(SD_METHODS) + 1), tab_dir)


# --------------------------------------------------------------------------------------- landmarks: q^alpha, ntri


LM_HO_PAIRS = (("tri-random", "tri-learned"), ("tri-random", "tri-akm"), ("tri-random", "tri-a0"),
               ("ntri-random", "ntri-learned"), ("nys-random", "nys-learned"), ("ntri-random", "tri-random"),
               ("nys-random", "rbf-random"))
# The other contrasts of the landmark study on the held-out sets: not in the pre-registered family, so shown with
# intervals and without tests. (first, second, what the contrast says)
LM_EXTRA = (("tri-akm", "tri-learned", "a law sampled, against k-means centres"),
            ("tri-random", "tri-box", "training points, against uniform draws from the bounding box"),
            ("tri-random", "tri-moments", "training points, against a Gaussian with their mean and covariance"),
            ("tri-random", "rbf-random", "triangle, against Gaussian, on the same centres"),
            ("ntri-learned", "tri-learned", "what whitening does for k-means centres"),
            ("nys-learned", "rbf-learned", "the same for the Gaussian code"),
            ("rbf-random", "rbf-learned", "the Gaussian code without whitening"))
LM_NAME = {"tri": "triangle", "ntri": "triangle, whitened", "rbf": "Gaussian", "nys": "Gaussian, whitened",
           "random": "random", "learned": "k-means", "akm": "$q^{d/(d+2)}$", "a0": "$q^0$", "a05": "$q^{1/2}$",
           "a2": "$q^2$", "box": "box", "moments": "moments"}


def _lm_name(v: str) -> str:
    code, src = v.split("-", 1)
    return f"{LM_NAME[code]}, {LM_NAME[src]}"


def landmarks_v6(lm_rows: list[dict], tab_dir, out: dict):
    """Split the landmarks study into the exploration sets (3 seeds) and the held-out sets (1 seed); test the held-out
    family; tabulate the centre diagnostics."""
    L = pd.DataFrame([r for r in lm_rows if r.get("variant") != "_diagnostics"])
    if L.empty:
        return
    S = L.groupby(["dataset", "variant"])["score"].mean().unstack()
    out["lm"] = S.loc[[d for d in S.index if d in EXPLORATION]]
    ho = S.loc[[d for d in S.index if d not in EXPLORATION]]
    out["lm_ho"] = ho
    if len(ho) >= 5:
        fam = planned_family(ho, None, [p for p in LM_HO_PAIRS if set(p) <= set(ho.columns)], list(ho.index))
        out["lm_ho_fam"] = fam
        rows = [[_lm_name(a) + " vs " + _lm_name(b), s["wtl"], _hl_cell(s), _fmt_p(s["p_sign_holm"]),
                 _fmt_p(s["p_wilcoxon_holm"])] for (a, b), s in fam.items()]
        _table("landmarks_heldout", ["Comparison", "W/T/L", r"HL median [95\% CI]", r"Sign $p$", r"Wilcoxon $p$"], rows,
               "lcccc", tab_dir)
        xrows = []
        for a, b, _ in LM_EXTRA:
            s = pair_stats(ho, None, a, b, list(ho.index))
            if s:
                xrows.append([_lm_name(a) + " vs " + _lm_name(b), s["wtl"], _hl_cell(s)])
        _table("landmarks_extra", ["Comparison", "W/T/L", r"HL median [95\% CI]"], xrows, "lcc", tab_dir)
    diags = [r for r in lm_rows if r.get("variant") == "_diagnostics"]
    if diags:
        rows = []
        for r in diags:
            for dd in r["diagnostics"]:
                rows.append({"dataset": r["dataset"], "seed": r["seed"], "d_int": r["d_int"], **dd})
        G = pd.DataFrame(rows).rename(columns={"source": "centres"})
        out["lm_diag"] = G
        out["lm_dint"] = G.groupby("dataset")["d_int"].first()
        agg = G.groupby(["centres", "dataset"])[["rel_log_density", "peripheral", "spacing"]].mean()
        # spacing (median nearest-centre distance) relative to random centres on the same set: scale-free
        agg["spacing"] = agg["spacing"] / agg.xs("random", level="centres")["spacing"].reindex(
            agg.index.get_level_values("dataset")).to_numpy()
        med = agg.groupby(level="centres").median()
        frac = agg.groupby(level="centres").apply(lambda x: (x["rel_log_density"] < 0).mean())
        out["lm_diag_med"], out["lm_diag_sparser"] = med, frac
        out["lm_diag_n"] = agg.groupby(level="centres").size()
        order = [c for c in ("random", "learned", "akm", "a0", "a05", "a2", "box", "moments") if c in med.index]
        trows = [[LM_NAME[c], f"{med.loc[c, 'rel_log_density']:+.2f}", f"{100 * med.loc[c, 'peripheral']:.1f}",
                  f"{med.loc[c, 'spacing']:.2f}", f"{int(round(frac[c] * agg.loc[c].shape[0]))}/{agg.loc[c].shape[0]}"]
                 for c in order]
        _table("landmarks_diag", ["Centres", "Rel. log density", r"Peripheral \%", "Spacing (vs random)",
                                  "Sparser than data"],
               trows, "lcccc", tab_dir)


SIM_DENS = {"homogeneous": "one Gaussian", "heterogeneous": "core + halo"}
SIM_SIG = {"core": "the core", "tail": "the tails"}


def fig_alpha(out: dict, save):
    """Score against the centre-law exponent alpha: real data (left) and the designed simulation (right)."""
    have_lm = "lm" in out and any(c.startswith("tri-a") for c in out["lm"].columns)
    have_sim = "sim" in out
    if not (have_lm or have_sim):
        return
    fig, axes = plt.subplots(1, 2 if have_lm and have_sim else 1, figsize=(7.0, 2.9), squeeze=False)
    axes = axes[0]
    i = 0
    if have_lm:
        ax = axes[i]
        i += 1
        dint = out.get("lm_dint", pd.Series(dtype=float))
        for tag, S, c, mk_ in (("exploration sets ({n}, 3 seeds)", out["lm"], style.MAGENTA, "o"),
                               ("held-out sets ({n}, 1 seed)", out.get("lm_ho"), style.BLUE, "s")):
            if S is None or S.empty:
                continue
            tag = tag.format(n=len(S))
            xs, ys, lo, hi = [], [], [], []
            for v, a in (("tri-a0", 0.0), ("tri-a05", 0.5), ("tri-random", 1.0), ("tri-a2", 2.0)):
                if v in S:
                    d = 100 * (S[v] - S["tri-random"]).dropna()
                    hl = stats.hodges_lehmann(d.to_numpy()) if (d.abs() > 0).any() else (0.0, 0.0, 0.0)
                    xs.append(a)
                    ys.append(hl[0])
                    lo.append(hl[0] - hl[1])
                    hi.append(hl[2] - hl[0])
            ax.errorbar(xs, ys, yerr=[lo, hi], color=c, marker=mk_, ms=4, lw=1.4, capsize=2, label=tag)
            if "tri-akm" in S:
                d = 100 * (S["tri-akm"] - S["tri-random"]).dropna()
                x = float((dint.reindex(d.index) / (dint.reindex(d.index) + 2)).median()) if len(dint) else 0.7
                ax.scatter([x], [d.median()], color=c, marker="*", s=70, zorder=4, edgecolor="white", lw=0.6)
            if "tri-learned" in S:
                d = 100 * (S["tri-learned"] - S["tri-random"]).dropna()
                ax.axhline(d.median(), color=c, lw=0.9, ls=(0, (3, 2)))
        ax.axhline(0, color=style.AXIS, lw=0.8)
        ax.set_xlabel(r"centre law $q^\alpha$:  exponent $\alpha$  (1 = random training points)")
        ax.set_ylabel("vs random centres (×100), HL median")
        ax.set_title("a · real data   (stars: α = d/(d+2);  dashed: k-means)", loc="left", fontsize=8)
        ax.legend(fontsize=7, frameon=False, loc="lower center")
    if have_sim:
        ax = axes[i]
        sim = out["sim"]
        cols = {("homogeneous", "core"): (style.GRAY, "o"), ("homogeneous", "tail"): ("#c9c9c9", "s"),
                ("heterogeneous", "core"): (style.MAGENTA, "o"), ("heterogeneous", "tail"): (style.BLUE, "s")}
        for (dens, sig), (c, mk_) in cols.items():
            for d_, ls in ((2, "-"), (8, ":")):
                sub = sim[(sim.density == dens) & (sim.signal == sig) & (sim.d == d_) & sim.variant.str.match(r"tri-a")]
                if sub.empty:
                    continue
                g = sub.groupby("alpha")["delta"].agg(["mean", "sem"])
                ax.errorbar(g.index, g["mean"], yerr=1.96 * g["sem"].fillna(0), color=c, marker=mk_, ms=3.5, lw=1.3,
                            ls=ls, capsize=1.5,
                            label=f"{SIM_DENS[dens]}, signal in {SIM_SIG[sig]}" if d_ == 2 else None)
        ax.axhline(0, color=style.AXIS, lw=0.8)
        ax.set_xlabel(r"exponent $\alpha$ (true density)")
        ax.set_ylabel(r"test $R^2$ vs $\alpha$ = 1 (×100)")
        ax.set_title("b · simulation   (solid d = 2, dotted d = 8)", loc="left", fontsize=8)
        ax.legend(fontsize=6.5, frameon=False, loc="lower left", ncol=1)
    fig.tight_layout()
    save(fig, "fig_alpha")


# --------------------------------------------------------------------------------------------------- simulation


def simulation(rows: list[dict], tab_dir, out: dict):
    if not rows:
        return
    S = pd.DataFrame(rows)
    S["alpha"] = S["variant"].str.extract(r"tri-a([0-9.]+)$")[0].astype(float)
    ref = S[S.variant == "tri-a1"].set_index(["d", "density", "signal", "seed"])["score"]
    S["delta"] = 100 * (S["score"] - S.set_index(["d", "density", "signal", "seed"]).index.map(ref).to_numpy())
    out["sim"] = S
    cells = []
    for (d_, dens, sig), sub in S.groupby(["d", "density", "signal"]):
        P = sub.pivot_table(index="seed", columns="variant", values="score") * 100
        tri = [c for c in P.columns if c.startswith("tri-a")]
        best = max(tri, key=lambda c: P[c].mean())

        def diff(a, b):
            if a not in P or b not in P:
                return "--"
            x = (P[a] - P[b]).dropna()
            return f"{x.mean():+.1f} ({x.std() / np.sqrt(len(x)):.1f})" if len(x) > 1 else f"{x.mean():+.1f}"

        cells.append([str(d_), SIM_DENS.get(dens, dens), SIM_SIG.get(sig, sig), f"{P['tri-a1'].mean():.1f}", best.replace("tri-a", ""),
                      diff("tri-a1", "tri-learned"), diff("tri-a1", "tri-a0"), diff("ntri-a1", "ntri-learned"),
                      diff("ntri-a1", "tri-a1"), diff("nys-a1", "nys-learned")])
    out["sim_cells"] = cells
    _table("simulation", ["$d$", "Density", "Signal", r"$R^2$", r"Best $\alpha$", r"$-$ $k$-means", r"$-$ flat",
                          r"whit. $-$ whit. $k$-means", r"whit. $-$ plain", r"Nys. $-$ Nys. $k$-means"],
           cells, "lllccccccc", tab_dir)


# ---------------------------------------------------------------------------------------------- kernel bias


def kernel_bias(rows: list[dict], out: dict, save):
    """Proposition 2(iii) checked: relative bias of the k-cell triangle kernel against k, log-log, per dataset; the
    slope is fitted where the bias exceeds the Monte Carlo noise."""
    if not rows:
        return
    B = pd.DataFrame(rows)
    slopes = {}
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for d, g in B.groupby("dataset"):
        g = g.sort_values("k")
        ok = (g["bias_rel"] > g["noise_rel"]) & (g["k"] >= 8)
        if ok.sum() >= 3:
            slopes[d] = float(np.polyfit(np.log(g.loc[ok, "k"]), np.log(g.loc[ok, "bias_rel"]), 1)[0])
        ax.plot(g["k"], g["bias_rel"], marker="o", ms=3, lw=1.1, color=style.MAGENTA, alpha=0.65)
    ks = np.array(sorted(B["k"].unique()), dtype=float)
    ref = B[B.k == 8]["bias_rel"].median()
    ax.plot(ks, ref * 8 / ks, color=style.INK, lw=1, ls=(0, (3, 2)), label="slope $-1$")
    ax.plot(ks, ref * np.sqrt(8 / ks), color=style.INK2, lw=1, ls=":", label="slope $-1/2$")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("centres per set $k$")
    ax.set_ylabel(r"$\|\mathbb{E}K_k-K_Q\|_F\,/\,\|K_Q\|_F$")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, "fig_kernel_bias")
    out["kbias"] = B
    out["kbias_slopes"] = pd.Series(slopes)


# ------------------------------------------------------------------------------------------------------ numbers


def usual_seeds(df: pd.DataFrame) -> pd.Series:
    """Each dataset's usual seed count: the most common count over its methods, one count per method (so a stray
    extra-seed file, or a part still running, cannot redefine it)."""
    c = df.groupby(["dataset", "method"])["seed"].nunique()
    return c.groupby(level="dataset").agg(lambda x: x.mode().max())


def complete_seeds(df: pd.DataFrame, usual: pd.Series | None = None) -> pd.DataFrame:
    """Drop every (dataset, method) whose seed count differs from the dataset's usual one, or whose seeds mix the
    wide and the v5 protocol. A part still running (a foundation model with one seed of three, a wide rerun half
    done) is then reported as missing, not as a mean over fewer or mixed seeds. Pass ``usual`` (from the full rows)
    when ``df`` holds only part of them, as the v5 rows that the wide reruns replaced do."""
    usual = usual_seeds(df) if usual is None else usual
    n = df.groupby(["dataset", "method"])["seed"].transform("nunique")
    short = n != df["dataset"].map(usual)
    if "grid" in df:  # a wide part still running: some seeds wide, the rest still the v5 rows it will replace
        wide = (df["grid"] == "wide").groupby([df["dataset"], df["method"]]).transform("mean")
        short |= (wide > 0) & (wide < 1)
    if short.any():
        print("[cbc] incomplete seeds, left out until finished:",
              sorted({(d, m) for d, m in df.loc[short, ["dataset", "method"]].itertuples(index=False)}))
    return df[~short]


def protocol_flips(d_old: pd.Series, d_new: pd.Series):
    """For each change of outcome between the old and the final protocol (Win / Tie / Loss for the first method), the
    datasets that made it, as readable text ('none' if no dataset did)."""
    from .report import DS_SHORT

    def kind(x):
        return "Win" if x > 1e-9 else ("Loss" if x < -1e-9 else "Tie")

    common = [k for k in d_new.index if k in d_old.index]
    for frm in ("Win", "Tie", "Loss"):
        for to in ("Win", "Tie", "Loss"):
            if frm != to:
                ds = [DS_SHORT.get(k, k) for k in common if kind(d_old[k]) == frm and kind(d_new[k]) == to]
                text = " and ".join([", ".join(ds[:-1]), ds[-1]]) if len(ds) > 1 else (ds[0] if ds else "none")
                yield frm, to, text


def _pair_vars(cmd, key: str, frame: pd.DataFrame, a: str, b: str, datasets=None) -> dict | None:
    """Emit 'a minus b' over datasets: W/T/L, wins, mean, Hodges-Lehmann with interval and the unadjusted sign p."""
    if a not in frame or b not in frame:
        return None
    s = pair_stats(frame, None, a, b, list(frame.index) if datasets is None else datasets)
    if s is None:
        return None
    cmd(f"{key}N", s["n"])
    cmd(f"{key}WL", s["wtl"])
    cmd(f"{key}Wins", s["w"])
    cmd(f"{key}Losses", s["l"])
    cmd(f"{key}Mean", f"{s['mean']:+.1f}")
    cmd(f"{key}HL", f"{s['hl']:+.2f}")
    cmd(f"{key}HLLo", f"{s['hl_lo']:+.2f}")
    cmd(f"{key}HLHi", f"{s['hl_hi']:+.2f}")
    cmd(f"{key}SignPRaw", _fmt_p(s["p_sign"]))
    return s


# ------------------------------------------------------------------------------------- post hoc: repeated restarts


RESTART_ROWS = (("bud", "random-8", "learned-8", "one set of 8 centres", "KEight"),
                ("bud", "random-32", "learned-32", "one set of 32", "KThirtyTwo"),
                ("bud", "random-128", "learned-128", "one set of 128", "KOneTwentyEight"),
                ("bud", "random-512", "learned-512", "one set of 512", "KFiveTwelveOne"),
                ("rs", "one-random", "one-learned", r"one set of $\min(2{,}720,n/4)$", "One"),
                "mid",
                ("mech", "random@1", "learned@1", "one set at each $k$ (680 columns)", "MOne"),
                ("rs", "random@4", "learned@4", "four sets at each $k$ (RTC against LTC)", "Full"),
                ("mech", "random@8", "learned@8", "eight sets at each $k$ (5,440 columns)", "MEight"),
                "mid",
                ("rs", "random@4", "sub32@4", "four sets, $k$-means on $32k$ points each", "SubThirtyTwo"),
                ("rs", "random@4", "sub8@4", "four sets, $k$-means on $8k$ points each", "SubEight"),
                ("rs", "random@4", "sub2@4", "four sets, $k$-means on $2k$ points each", "SubTwo"))


def _complete(df: pd.DataFrame) -> pd.DataFrame:
    """Only the datasets whose seeds are all in, as everywhere else: a run still going shows as missing."""
    n = df.groupby("dataset")["seed"].nunique()
    return df[df.dataset.map(n) == n.max()]


def budget_study(rows: list[dict], out: dict):
    """E21 (post hoc): one small set of centres; scores averaged over the repeated draws, then over seeds."""
    B = pd.DataFrame(rows)
    if len(B):
        out["bud"] = _complete(B).groupby(["dataset", "variant"])["score"].mean().unstack()


def restarts_study(rows: list[dict], out: dict, tab_dir):
    """E19 (post hoc): random against k-means centres with the number of sets, and the amount of clustering, varied."""
    R = pd.DataFrame(rows)
    if R.empty:
        return
    R = _complete(R)
    out["rs"] = R.groupby(["dataset", "variant"])["score"].mean().unstack()
    out["rs_rank"] = R.groupby(["dataset", "variant"])["rank99"].mean().unstack()
    out["rs_align"] = R.groupby(["dataset", "variant"])["alignment"].mean().unstack()
    out["rs_one_k"] = R[R.variant == "one-random"].groupby("dataset")["n_cols"].mean()
    G = out.get("mech_diag")
    body = []
    for row in RESTART_ROWS:
        if row == "mid":
            if body and body[-1] != "mid":
                body.append("mid")
            continue
        src, a, b, label, _ = row
        M = out.get(src)
        if M is None or a not in M or b not in M:
            continue
        s = pair_stats(M, None, a, b, list(M.index))
        if s is None:
            continue
        if src == "rs":  # medians over datasets: one set (HIGGS) has several times the directions of the others
            dirs = f"{out['rs_rank'][a].median():.0f} / {out['rs_rank'][b].median():.0f}"
        elif src == "mech" and G is not None and len(G):
            g = G[G.M == int(a.split("@")[1])].groupby(["family", "dataset"])["rank99"].mean().unstack(0).median()
            dirs = f"{g['random']:.0f} / {g['learned']:.0f}"
        else:
            dirs = "--"
        body.append([label, s["wtl"], _hl_cell(s), f"{s['mean']:+.1f}", dirs])
    while body and body[-1] == "mid":
        body.pop()
    _table("restarts", ["Random against $k$-means centres", "W/T/L", r"HL median [95\% CI]", "Mean", "Directions"], body,
           "lcccc", tab_dir)


def ablation_wide(rows: list[dict], out: dict):
    """E20: the triangle code alone, and the bank without it, against the whole bank under the final protocol."""
    A = pd.DataFrame(rows)
    if len(A):
        out["abw"] = _complete(A).groupby(["dataset", "variant"])["score"].mean().unstack()


# context for the text (no tests): records over all sets or the held-out ones, outside the planned family
CONTEXT = (("rsc_l2", "linear_l2"), ("scf_l2", "linear_l2"), ("kmtri_l2", "linear_l2"), ("scf_local_l2", "linear_l2"),
           ("kmtri_l2", "scf_l2"), ("rsc_l2", "rff_l2"), ("rsc_l2", "mlp"), ("rsc_l2", "hgb"), ("rsc_l2", "rf"),
           ("rsc_l2", "catboost"), ("rsc_l2", "realmlp"), ("rsc_l2", "tabm"), ("rsc_l2", "rsc_local_l2"),
           ("nystrom_l2", "rf"), ("nystrom_l2", "hgb"), ("tabicl", "rsc_l2"), ("tabpfn", "rsc_l2"), ("tabicl", "tabm"),
           ("tabicl", "nystrom_l2"), ("tabicl", "hgb"), ("tabicl", "rf"), ("tabpfn", "catboost"),
           ("tabicl", "catboost"), ("tabicl", "realmlp"))


def _directions(out: dict, cmd):
    """Principal directions of the stacked code per dataset, and whether the lead in directions goes with a lead in score."""
    from scipy.stats import spearmanr

    from .report import DS_SHORT

    R = out["mech_diag"].groupby(["dataset", "family", "M"])["rank99"].mean().unstack(["family", "M"])
    R = R.loc[R.index.intersection(out["mech"].index)]
    for fam, lab in (("random", "Random"), ("learned", "Learned")):
        for m, w in ((1, "MOne"), (8, "MEight")):
            cmd(f"MechRankMed{lab}{w}", f"{R[(fam, m)].median():.0f}")
    top = (R[("random", 8)] - R[("learned", 8)]).idxmax()  # the dataset that dominates a mean over datasets
    cmd("MechRankTopSet", DS_SHORT.get(top, top))
    cmd("MechRankTopRandomMEight", f"{R.loc[top, ('random', 8)]:.0f}")
    cmd("MechRankTopLearnedMEight", f"{R.loc[top, ('learned', 8)]:.0f}")
    M = out["mech"].loc[R.index]
    cmd("MechRankTopScoreGap", f"{100 * (M.loc[top, 'random@8'] - M.loc[top, 'learned@8']):+.1f}")
    rho, p = spearmanr(M["random@4"] - M["learned@4"], R[("random", 4)] - R[("learned", 4)])
    cmd("MechDirScoreRho", f"{rho:+.2f}")
    cmd("MechDirScoreP", f"{p:.2f}")


def posthoc_numbers(out: dict, cmd):
    """Quarto variables for the post hoc control (Ph*), the rerun ablation (Abw*) and context records (Rec*, RecHo*)."""
    from .report import mk

    for src, a, b, _, key in (r for r in RESTART_ROWS if r != "mid"):
        if out.get(src) is not None and {a, b} <= set(out[src].columns):
            _pair_vars(cmd, f"Ph{key}", out[src], a, b)
    if out.get("mech") is not None:
        _pair_vars(cmd, "PhLearnedEightVsOne", out["mech"], "learned@8", "learned@1")
        if out.get("mech_diag") is not None and len(out["mech_diag"]):
            _directions(out, cmd)
        _pair_vars(cmd, "PhMFour", out["mech"], "random@4", "learned@4")
        _pair_vars(cmd, "PhKFiveTwelve", out["mech"], "random-k=512", "learned-k=512")
    if out.get("rs") is not None:
        cmd("NPhDatasets", len(out["rs"]))
        # is the lead at four sets per k larger than the lead with a single set? (a difference of differences)
        for key, src, one in (("PhStackVsOnePerK", "mech", ("random@1", "learned@1")),
                              ("PhStackVsOneLarge", "rs", ("one-random", "one-learned"))):
            M = out.get(src)
            if M is not None and {"random@4", "learned@4", *one} <= set(M.columns):
                gaps = pd.DataFrame({"four": M["random@4"] - M["learned@4"], "one": M[one[0]] - M[one[1]]})
                _pair_vars(cmd, key, gaps, "four", "one")
        _pair_vars(cmd, "PhOneLearnedVsLtc", out["rs"], "one-learned", "learned@4")
        _pair_vars(cmd, "PhRtcVsOneRandom", out["rs"], "random@4", "one-random")
        _pair_vars(cmd, "PhRtcVsOneLearned", out["rs"], "random@4", "one-learned")
        for v in out["rs_rank"]:
            cmd(f"PhRank{mk(v.replace('@', '_at_').replace('-', '_'))}", f"{out['rs_rank'][v].mean():.0f}")
        for v in out["rs_align"]:
            if out["rs_align"][v].notna().any():
                cmd(f"PhAlign{mk(v.replace('@', '_at_').replace('-', '_'))}", f"{out['rs_align'][v].mean():.3f}")
        cmd("PhOneKMin", f"{out['rs_one_k'].min():,.0f}")
        cmd("PhOneKMax", f"{out['rs_one_k'].max():,.0f}")
    if out.get("abw") is not None:
        cmd("NAbwDatasets", len(out["abw"]))
        _pair_vars(cmd, "AbwOnlyTri", out["abw"], "only:kmeans-tri", "full")
        _pair_vars(cmd, "AbwDropTri", out["abw"], "drop:kmeans-tri", "full")
    if "mean_all" in out:
        M = out["mean_all"]
        ho = [d for d in M.index if d not in EXPLORATION]
        for a, b in CONTEXT:
            _pair_vars(cmd, f"Rec{mk(a)}Vs{mk(b)}", M, a, b)
            _pair_vars(cmd, f"RecHo{mk(a)}Vs{mk(b)}", M, a, b, ho)
        hard = [d for d in ho if REGISTRY[d].difficulty == "hard"]
        _pair_vars(cmd, "HoHardRtcVsLtc", M, "rsc_l2", "kmtri_l2", hard)
        for met, lab in (("accuracy", "Acc"), ("auc", "Auc"), ("r2", "Rsq")):
            from .data import metric_of

            _pair_vars(cmd, f"HoRtcVsLtc{lab}", M, "rsc_l2", "kmtri_l2", [d for d in ho if metric_of(d) == met])


# every study in the submission: experiment, what it asks, whether its L2 and kernel fits follow the final protocol
STUDIES = (("benchmark", "Benchmark and the planned comparisons", "final"),
           ("soft_random", "Sets per $k$, split over $k$, bagging, seeding", "final"),
           ("restarts", "One large set, and lighter clustering (post hoc)", "final"),
           ("budget", "One small set of centres (post hoc)", "final"),
           ("landmarks", "Centre laws and whitening", "final"),
           ("soft_activation", "Activation and normalisation", "final"),
           ("tri_threshold", "Median in place of mean distance (post hoc)", "final"),
           ("ablation_wide", "Triangle code alone and left out (post hoc)", "final"),
           ("ablation", "Ablation of every family", "first"),
           ("combine", "Consensus and crossing", "first"),
           ("random_partitions", "Random partitions", "first"),
           ("granularity", "Granularity", "first"),
           ("extensions", "Per-feature cells", "first"),
           ("noise", "Noise columns", "first"),
           ("append", "Codes appended to raw inputs", "first"),
           ("label_efficiency", "Label efficiency", "first"),
           ("multitask", "Many targets", "first"))


def studies_table(load, out: dict, tab_dir):
    """Which study used which datasets, with how many seeds and under which protocol, read from the raw results."""
    body = []
    for exp, label, protocol in STUDIES:
        seeds: dict[str, set] = {}
        for r in load(exp):
            if "dataset" in r:
                seeds.setdefault(r["dataset"], set()).add(r.get("seed"))
        if not seeds:
            continue
        ex = [len(v) for d, v in seeds.items() if d in EXPLORATION]
        ho = [len(v) for d, v in seeds.items() if d not in EXPLORATION]

        def span(x):
            return "--" if not x else (f"{min(x)}" if min(x) == max(x) else f"{min(x)}--{max(x)}")

        body.append([label, str(len(ex)), span(ex), str(len(ho)), span(ho), protocol])
    _table("studies", ["Study", "Exploration sets", "Seeds", "Held-out sets", "Seeds", "Protocol"], body,
           "lccccc", tab_dir)


def protocol_facts(results_dir, cmd):
    """The fit that prompted the change of solver tolerance, and the datasets too small for all 2,720 columns."""
    from .report import DS_SHORT

    def nystrom(folder):
        sc = {}
        for f in folder.glob("dataset=fremtpl__part=wide_rtc__seed=*.json"):
            for r in json.loads(f.read_text()).get("rows", []):
                if r["method"] == "nystrom_l2":
                    sc[r["seed"]] = r["score"]
        return sc

    old = nystrom(results_dir / "archive" / "v6_tol1e-4" / "benchmark")
    new = nystrom(results_dir / "raw" / "benchmark")
    if old and new:
        worst = min(old, key=old.get)
        if worst in new:
            cmd("ProtoStallOld", f"{old[worst]:.2f}")
            cmd("ProtoStallNew", f"{new[worst]:.2f}")
    # a value of k is used only if the training split holds four points per cell
    from .report import ROOT

    manifest = ROOT / "configs" / "data_manifest.reference.json"
    if not manifest.exists():
        return
    cols = {d: 4 * sum(k for k in (8, 32, 128, 512) if 4 * k <= round(0.8 * m["n"]))
            for d, m in json.loads(manifest.read_text()).items()}
    few = sorted((d for d in cols if cols[d] < max(cols.values())), key=lambda d: cols[d])
    cmd("NFewerCols", len(few))
    cmd("NFewerColsHeldOut", sum(d not in EXPLORATION for d in few))
    if few:
        cmd("FewerColsMin", cols[few[0]])
        cmd("FewerColsMinSet", DS_SHORT.get(few[0], few[0]))


def v6_numbers(out: dict, cmd):
    """Quarto variables for the v6 evidence (prefixes: Ho = held-out family, All = 30 sets, Nar = v5 grid,
    Sens = without the split-sensitive sets, Edge, Cal, Lm*, Sim*)."""
    from .report import mk

    for fam_key, pre in (("fam_ho", "Ho"), ("fam_all", "All"), ("fam_narrow", "Nar"), ("fam_sens", "Sens")):
        for (a, b), s in out.get(fam_key, {}).items():
            k = f"{pre}{mk(a)}Vs{mk(b)}"
            cmd(f"{k}N", s["n"])
            cmd(f"{k}WL", s["wtl"])
            cmd(f"{k}Wins", s["w"])
            cmd(f"{k}Losses", s["l"])
            cmd(f"{k}Ties", s["n"] - s["w"] - s["l"])
            cmd(f"{k}Mean", f"{s['mean']:+.1f}")
            cmd(f"{k}Median", f"{s['median']:+.1f}")
            cmd(f"{k}HL", f"{s['hl']:+.2f}")
            cmd(f"{k}HLLo", f"{s['hl_lo']:+.2f}")
            cmd(f"{k}HLHi", f"{s['hl_hi']:+.2f}")
            cmd(f"{k}SignP", _fmt_p(s["p_sign_holm"]))
            cmd(f"{k}P", _fmt_p(s["p_wilcoxon_holm"]))
            cmd(f"{k}SignPRaw", _fmt_p(s["p_sign"]))
            cmd(f"{k}PRaw", _fmt_p(s["p_wilcoxon"]))
            cmd(f"{k}Decided", s["w"] + s["l"])
            if "p_sign_holm" in s:
                cmd(f"{k}Verdict", verdict(s, a, b))
                if pre == "Ho" and verdict(s, a, b).endswith("better"):
                    cmd(f"{k}Flips", flips_to_lose(out[fam_key], (a, b)))
            bz = s["bayes"]
            cmd(f"{k}BayesBetter", f"{bz['better']:.2f}")
            cmd(f"{k}BayesRope", f"{bz['rope']:.2f}")
            cmd(f"{k}BayesWorse", f"{bz['worse']:.2f}")
            if "re" in s:
                re = s["re"]
                cmd(f"{k}ReMu", f"{re['mu']:+.2f}")
                cmd(f"{k}ReLo", f"{re['lo']:+.2f}")
                cmd(f"{k}ReHi", f"{re['hi']:+.2f}")
                cmd(f"{k}ReTau", f"{re['tau']:.2f}")
                cmd(f"{k}BeyondWins", s["beyond_2se"][0])
                cmd(f"{k}BeyondLosses", s["beyond_2se"][1])
    fam, row = out.get("fam_ho", {}), ("rsc_l2", "kmtri_l2")
    if row in fam:  # the guide takes this row apart: Holm multiplies the smallest of m p-values by m, the next by m - 1
        cmd("HoRscLTwoVsKmtriLTwoHolmFactor", len(fam) - sorted(fam, key=lambda q: fam[q]["p_sign"]).index(row))
    for (a, b, key), s in out.get("scaling_ctl", {}).items():
        if s:
            k = f"Scl{mk(key)}{mk(a)}Vs{mk(b)}"
            cmd(f"{k}WL", s["wtl"])
            cmd(f"{k}HL", f"{s['hl']:+.2f}")
            cmd(f"{k}HLLo", f"{s['hl_lo']:+.2f}")
            cmd(f"{k}HLHi", f"{s['hl_hi']:+.2f}")
            cmd(f"{k}SignP", _fmt_p(s["p_sign"]))
    pr = out.get("proto")
    if pr:
        cmd("ProtoN", len(pr["sets"]))
        cmd("ProtoNHeldOut", pr["n_heldout"])
        for st, _ in STAGES:
            for (a, b), s in pr["fam"][st].items():
                if s:
                    k = f"Proto{mk(st)}{mk(a)}Vs{mk(b)}"
                    cmd(f"{k}WL", s["wtl"])
                    cmd(f"{k}HL", f"{s['hl']:+.2f}")
                    cmd(f"{k}HLLo", f"{s['hl_lo']:+.2f}")
                    cmd(f"{k}HLHi", f"{s['hl_hi']:+.2f}")
        for m, (grid, conv) in pr["gain"].items():
            cmd(f"ProtoGain{mk(m)}Grid", f"{grid:+.2f}")
            cmd(f"ProtoGain{mk(m)}Conv", f"{conv:+.2f}")
            cmd(f"ProtoGain{mk(m)}Both", f"{grid + conv:+.2f}")
    cv = out.get("conv")
    if cv:
        cmd("ConvNFits", f"{cv['n']:,}")
        cmd("ConvNAtCap", cv["at_cap"])
        cmd("ConvMaxIterSeen", f"{cv['max_iter_seen']:,}")
        cmd("ConvLimit", f"{cv['limit']:,}")
        cmd("ConvNPath", f"{cv['n_path']:,}")
        cmd("ConvPathCapped", cv["path_capped"])
        cmd("ConvNOldCap", f"{cv['n_old_cap']:,}")
    co = out.get("conv_old")
    if co and co["files"]:
        cmd("ConvOldLimit", f"{co['limit']:,}")
        cmd("ConvOldNCapped", co["capped"])
        cmd("ConvOldNCappedCovertype", co["capped_covertype"])
        cmd("ConvOldNFiles", co["files"])
    for (a, b), s in out.get("fam_ho", {}).items():
        sn = out.get("fam_narrow", {}).get((a, b))
        if sn is not None:
            for frm, to, names in protocol_flips(sn["d"], s["d"]):
                cmd(f"Flip{mk(a)}Vs{mk(b)}{frm}To{to}", names)
    cmd("NHeldOut", out.get("n_heldout", 0))
    cmd("NHeldOutCls", out.get("n_heldout_cls", 0))
    cmd("NHeldOutReg", out.get("n_heldout", 0) - out.get("n_heldout_cls", 0))
    cmd("NExploration", len(EXPLORATION))
    cmd("ExplorationSets", ", ".join(out.get("exploration_pretty", [])))
    cmd("Rope", f"{ROPE:.1f}")
    E = out.get("edges")
    if E is not None and not E.empty:
        for m in E.index:
            for col in ("any", "weak", "strong", "bw"):
                for g in ("narrow", "wide"):
                    v = E.loc[m].get((col, g))
                    if v is not None and pd.notna(v):
                        cmd(f"Edge{mk(m)}{mk(col)}{mk(g)}", f"{v:.0f}")
        wide_any = E[("any", "wide")].dropna() if ("any", "wide") in E else pd.Series(dtype=float)
        if len(wide_any):
            cmd("EdgeWideMax", f"{wide_any.max():.0f}")
            cmd("EdgeWideMaxMethod", SHORT.get(wide_any.idxmax(), wide_any.idxmax()))
    cal = out.get("calib", {})
    if cal:
        cmd("NCalSets", cal["n_sets"])
        M = cal["cal"]
        for m in M.index.get_level_values(1).unique():
            sub = M.xs(m, level="method")
            for c in ("log_loss", "brier", "ece"):
                if c in sub and sub[c].notna().any():
                    cmd(f"Cal{mk(m)}{mk(c)}", f"{sub[c].median():.3f}")
        for c in ("log_loss", "brier", "ece"):
            x = cal.get(f"rtc_ltc_{c}")
            if x:
                cmd(f"CalRtcLtc{mk(c)}WL", f"{x['w']}/{x['l']}")
                cmd(f"CalRtcLtc{mk(c)}Wins", x["w"])
                cmd(f"CalRtcLtc{mk(c)}N", x["n"])
                cmd(f"CalRtcLtc{mk(c)}SignP", _fmt_p(x["p_sign"]))
    if "gap_ci" in out:
        for m, (lo, hi) in out["gap_ci"].items():
            cmd(f"Gap{mk(m)}Lo", f"{100 * lo:.1f}")
            cmd(f"Gap{mk(m)}Hi", f"{100 * hi:.1f}")
    for (a, b), s in out.get("lm_ho_fam", {}).items():
        k = f"LmHo{mk(a)}Vs{mk(b)}"
        cmd(f"{k}WL", s["wtl"])
        cmd(f"{k}Wins", s["w"])
        cmd(f"{k}HL", f"{s['hl']:+.2f}")
        cmd(f"{k}HLLo", f"{s['hl_lo']:+.2f}")
        cmd(f"{k}HLHi", f"{s['hl_hi']:+.2f}")
        cmd(f"{k}SignP", _fmt_p(s["p_sign_holm"]))
        cmd(f"{k}P", _fmt_p(s["p_wilcoxon_holm"]))
        cmd(f"{k}BayesRope", f"{s['bayes']['rope']:.2f}")
        cmd(f"{k}Verdict", verdict(s))
    if "lm_ho" in out:
        cmd("NLmHeldOut", len(out["lm_ho"]))
        if {"ntri-random", "ntri-learned"} <= set(out["lm_ho"].columns):  # the largest gap inside the "equivalent" row
            from .report import DS_SHORT

            d = 100 * (out["lm_ho"]["ntri-random"] - out["lm_ho"]["ntri-learned"]).dropna()
            cmd("LmHoNtriWorstSet", DS_SHORT.get(d.abs().idxmax(), d.abs().idxmax()).split(" (")[0])
            cmd("LmHoNtriWorst", f"{d[d.abs().idxmax()]:+.1f}")
        for a, b, _ in LM_EXTRA:
            _pair_vars(cmd, f"LmX{mk(a)}Vs{mk(b)}", out["lm_ho"], a, b)
    if "lm" in out:
        L = out["lm"]
        for a, b in LM_HO_PAIRS:
            if a in L and b in L:
                d = 100 * (L[a] - L[b])
                hl = stats.hodges_lehmann(d.to_numpy())
                k = f"LmEx{mk(a)}Vs{mk(b)}"
                cmd(f"{k}WL", f"{int((d > 1e-9).sum())}/{int((d.abs() <= 1e-9).sum())}/{int((d < -1e-9).sum())}")
                cmd(f"{k}HL", f"{hl[0]:+.2f}")
                cmd(f"{k}HLLo", f"{hl[1]:+.2f}")
                cmd(f"{k}HLHi", f"{hl[2]:+.2f}")
    if "lm_diag_med" in out:
        med, frac = out["lm_diag_med"], out["lm_diag_sparser"]
        for c in med.index:
            cmd(f"LmDiag{mk(c)}RelLogDensity", f"{med.loc[c, 'rel_log_density']:+.2f}")
            cmd(f"LmDiag{mk(c)}Peripheral", f"{100 * med.loc[c, 'peripheral']:.1f}")
            cmd(f"LmDiag{mk(c)}SparserShare", f"{100 * frac[c]:.0f}")
            cmd(f"LmDiag{mk(c)}SparserN", int(round(frac[c] * out["lm_diag_n"][c])))
        dint = out["lm_dint"]
        cmd("LmDintMin", f"{dint.min():.1f}")
        cmd("LmDintMax", f"{dint.max():.1f}")
        cmd("LmDintMedian", f"{dint.median():.1f}")
        a = dint / (dint + 2)
        cmd("LmAlphaKmMin", f"{a.min():.2f}")
        cmd("LmAlphaKmMax", f"{a.max():.2f}")
        cmd("LmAlphaKmMedian", f"{a.median():.2f}")
        cmd("NLmDintBelowOne", int((dint < 1).sum()))
        from .report import DS_PRETTY

        cmd("LmDintBelowOneSets", _and([DS_PRETTY.get(d, d) for d in dint.index[dint < 1]]))
    if "mech" in out:  # intervals for the exploratory mechanism claims (equivalence needs a margin, non-support a size)
        M = out["mech"]

        def hl(a, b, key):
            if a in M and b in M:
                d = (100 * (M[a] - M[b])).dropna()
                if len(d) >= 5:
                    e, lo, hi = stats.hodges_lehmann(d.to_numpy())
                    cmd(f"{key}HL", f"{e:+.1f}")
                    cmd(f"{key}Lo", f"{lo:+.1f}")
                    cmd(f"{key}Hi", f"{hi:+.1f}")
                    return lo, hi
            return None

        bounds = [hl(f"random-k={k}", "random@4", f"MechCi{mk(f'k{k}')}") for k in (8, 32, 128, 512)]
        bounds = [b for b in bounds if b]
        if bounds:  # H3: every split of the same budget, against the default stack of all four k
            cmd("MechSplitCiLo", f"{min(b[0] for b in bounds):+.1f}")
            cmd("MechSplitCiHi", f"{max(b[1] for b in bounds):+.1f}")
        hl("learned@1", "random@1", "MechCiLearnedVsRandomMOne")      # H5
        hl("bagged@4", "learned@4", "MechCiBaggedVsLearned")           # H6
        hl("bagged@4", "random@4", "MechCiBaggedVsRandom")
        hl("random@8", "learned@8", "MechCiRandomVsLearnedMEight")     # H4 (accuracy side)
        hl("kpp@4", "learned@4", "MechCiKppVsLearned")
    if "act" in out:
        A = out["act"]
        for v in ("triangle-norm", "gaussian", "softmax"):
            if v in A and "triangle" in A:
                d = (100 * (A[v] - A["triangle"])).dropna()
                if len(d) >= 5:
                    e, lo, hi = stats.hodges_lehmann(d.to_numpy())
                    k = mk(v.replace("-", "_"))
                    cmd(f"ActCi{k}HL", f"{e:+.1f}")
                    cmd(f"ActCi{k}Lo", f"{lo:+.1f}")
                    cmd(f"ActCi{k}Hi", f"{hi:+.1f}")
    if "kbias_slopes" in out and len(out["kbias_slopes"]):
        sl, B = out["kbias_slopes"], out["kbias"]
        cmd("NKBiasDatasets", len(sl))
        cmd("KBiasSlopeMedian", f"{sl.median():.2f}")
        cmd("KBiasSlopeMin", f"{sl.min():.2f}")
        cmd("KBiasSlopeMax", f"{sl.max():.2f}")
        for k in (8, 512):
            v = B[B.k == k]["bias_rel"]
            if len(v):
                cmd(f"KBiasRelK{mk(str(k))}", f"{100 * v.median():.1f}")
    if "sim" in out:
        S = out["sim"]
        cmd("NSimSeeds", S["seed"].nunique())
        cmd("NSimSettings", S.groupby(["d", "density", "signal"]).ngroups)
        for (d_, dens, sig), sub in S.groupby(["d", "density", "signal"]):
            P = sub.pivot_table(index="seed", columns="variant", values="score") * 100
            k = f"Sim{mk(f'd{d_}')}{mk(dens)}{mk(sig)}"
            for a, b in (("tri-a1", "tri-learned"), ("tri-a1", "tri-a0"), ("ntri-a1", "ntri-learned"),
                         ("ntri-a1", "tri-a1"), ("nys-a1", "nys-learned"), ("tri-a2", "tri-a1"), ("tri-a0.5", "tri-a1")):
                if a in P and b in P:
                    x = (P[a] - P[b]).dropna()
                    cmd(f"{k}{mk(a)}Vs{mk(b)}", f"{x.mean():+.1f}")
            tri = [c for c in P.columns if c.startswith("tri-a")]
            cmd(f"{k}BestAlpha", max(tri, key=lambda c: P[c].mean()).replace("tri-a", ""))
            cmd(f"{k}RTwo", f"{P['tri-a1'].mean():.1f}")
            cmd(f"{k}RTwoRaw", f"{P['tri-a1'].mean() / 100:.2f}")
