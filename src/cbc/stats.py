"""Multi-dataset comparison statistics (Demsar, 2006).

* Friedman test on per-dataset average ranks.
* Nemenyi critical difference  CD = q_alpha * sqrt(k (k+1) / (6 N)).
* Paired Wilcoxon signed-rank tests of one method against each other method,
  Holm-corrected.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def average_ranks(score_table: pd.DataFrame) -> pd.Series:
    """``score_table``: rows = datasets, cols = methods, higher is better."""
    ranks = score_table.rank(axis=1, ascending=False, method="average")
    return ranks.mean(axis=0).sort_values()


def friedman(score_table: pd.DataFrame) -> dict:
    stat, p = stats.friedmanchisquare(*[score_table[c].to_numpy() for c in score_table.columns])
    return {"chi2": float(stat), "p": float(p)}


def nemenyi_cd(k: int, n: int, alpha: float = 0.05) -> float:
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6.0 * n)))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def wilcoxon_vs(score_table: pd.DataFrame, ref: str) -> pd.DataFrame:
    rows, raw = [], {}
    for c in score_table.columns:
        if c == ref:
            continue
        d = score_table[ref] - score_table[c]
        if np.allclose(d, 0):
            p = 1.0
        else:
            p = float(stats.wilcoxon(score_table[ref], score_table[c], zero_method="zsplit").pvalue)
        raw[c] = p
        rows.append({"method": c, "wins": int((d > 1e-12).sum()), "ties": int((d.abs() <= 1e-12).sum()),
                     "losses": int((d < -1e-12).sum()), "mean_diff": float(d.mean()), "p": p})
    df = pd.DataFrame(rows)
    adj = holm(raw)
    df["p_holm"] = df["method"].map(adj)
    return df
