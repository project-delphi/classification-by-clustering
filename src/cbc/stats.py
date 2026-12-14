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


# --------------------------------------------------------------------------- v6 (review): paired comparisons
# The confirmatory tests compare two methods across datasets. Besides the Wilcoxon signed-rank test, reviewers asked
# for a test that needs no common scale across metrics (the sign test), an estimate with an interval
# (Hodges-Lehmann), a Bayesian signed-rank analysis with a region of practical equivalence [Benavoli et al. 2017],
# and an estimate that uses each dataset's seed-to-seed uncertainty (a random-effects model).


def sign_test(d) -> float:
    """Two-sided exact sign test on the non-zero differences."""
    d = np.asarray(d, dtype=float)
    w, losses = int((d > 0).sum()), int((d < 0).sum())
    return float(stats.binomtest(w, w + losses).pvalue) if w + losses else 1.0


def _signed_rank_null(n: int) -> np.ndarray:
    """Exact null distribution P(T+ = t), t = 0..n(n+1)/2, of the Wilcoxon signed-rank statistic."""
    c = np.zeros(n * (n + 1) // 2 + 1)
    c[0] = 1.0
    for r in range(1, n + 1):
        c[r:] = c[r:] + c[:-r].copy()
    return c / c.sum()


def hodges_lehmann(d, alpha: float = 0.05) -> tuple[float, float, float]:
    """Hodges-Lehmann estimate (median of the Walsh averages) with its exact distribution-free interval.

    The interval is [W_(c), W_(M - c + 1)] over the sorted Walsh averages, c the largest integer with
    P(T+ <= c - 1) <= alpha / 2 under the null; its coverage is at least 1 - alpha.
    """
    d = np.asarray(d, dtype=float)
    n = len(d)
    i, j = np.triu_indices(n)
    walsh = np.sort((d[i] + d[j]) / 2.0)
    est = float(np.median(walsh))
    cdf = np.cumsum(_signed_rank_null(n))
    c = int(np.searchsorted(cdf, alpha / 2.0, side="right"))  # number of t with P(T+ <= t) <= alpha/2
    c = max(c, 1)
    return est, float(walsh[c - 1]), float(walsh[len(walsh) - c])


def bayes_signed_rank(d, rope: float, prior: float = 0.5, n_samples: int = 20000, seed: int = 0) -> dict:
    """Bayesian signed-rank test [Benavoli et al. 2017]: posterior probabilities that the first method is
    practically worse, equivalent (|difference| <= rope) or better.

    A Dirichlet process with a pseudo-observation at zero of weight ``prior``; for each posterior draw of weights w,
    the mass of pairs (i, j) whose Walsh average lies left of, inside or right of the rope; a region's probability is
    the share of draws in which it holds the most mass (as in the ``baycomp`` package).
    """
    z = np.concatenate([[0.0], np.asarray(d, dtype=float)])
    S = z[:, None] + z[None, :]
    left, right = (S < -2 * rope).astype(float), (S > 2 * rope).astype(float)
    mid = 1.0 - left - right
    rng = np.random.default_rng(seed)
    a = np.ones(len(z))
    a[0] = prior
    W = rng.dirichlet(a, n_samples)
    th = np.stack([np.einsum("si,ij,sj->s", W, M, W) for M in (left, mid, right)], axis=1)
    win = th.argmax(axis=1)
    return {"worse": float((win == 0).mean()), "rope": float((win == 1).mean()), "better": float((win == 2).mean())}


def random_effects(diff, se, se_floor: float = 0.05) -> dict:
    """DerSimonian-Laird random-effects mean of per-dataset differences with standard errors ``se``.

    Datasets are weighted by 1 / (se^2 + tau^2); tau is the between-dataset standard deviation of the true effect.
    Standard errors below ``se_floor`` (in the units of ``diff``) are raised to it, so a dataset whose seeds agree
    exactly does not take all the weight.
    """
    y = np.asarray(diff, dtype=float)
    v = np.maximum(np.asarray(se, dtype=float), se_floor) ** 2
    w = 1.0 / v
    ybar = float((w * y).sum() / w.sum())
    q = float((w * (y - ybar) ** 2).sum())
    k = len(y)
    tau2 = max(0.0, (q - (k - 1)) / (w.sum() - (w * w).sum() / w.sum())) if k > 1 else 0.0
    ws = 1.0 / (v + tau2)
    mu = float((ws * y).sum() / ws.sum())
    s = float(np.sqrt(1.0 / ws.sum()))
    return {"mu": mu, "lo": mu - 1.96 * s, "hi": mu + 1.96 * s, "tau": float(np.sqrt(tau2)),
            "p": float(2 * stats.norm.sf(abs(mu) / s))}
