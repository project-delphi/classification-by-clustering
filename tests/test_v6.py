"""Tests for the review-round (v6) code: the exact ridge path, the wide protocol's helpers, the new statistics,
calibration metrics, the reporting helpers, and numerical checks of the new theory (scale equivariance,
whitening's dependence on the landmarks' span, the 1/k bias)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from cbc import heads, metrics, report_v6, stats
from cbc.encoders import triangle
from cbc.heads import (
    edge_of,
    fit_ridge,
    linear_head,
    ridge_val_scores,
    select_and_fit,
    select_ridge_path,
    solver_info,
    warm_from,
)


def _reg_data(n=300, p=40, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = X[:, :5] @ rng.standard_normal(5) + 0.3 * rng.standard_normal(n)
    return X, y


# ------------------------------------------------------------------------------------------------ logistic convergence


def _weak_imbalanced(n=3000, p=200, seed=0):
    """A weak-signal, 5%-positive problem with many correlated columns: where lbfgs at tol 1e-4 stops early."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, 5))
    X = (Z @ rng.standard_normal((5, p)) + 0.05 * rng.standard_normal((n, p))).astype(np.float32) / 10
    y = (Z[:, 0] + 2.5 * rng.standard_normal(n) > 4.0).astype(int)
    return X, y


def test_wide_logistic_runs_to_convergence():
    X, y = _weak_imbalanced()
    narrow, wide = linear_head("classification", "l2", 1e3), linear_head("classification", "l2", 1e3, wide=True)
    assert narrow.tol == 1e-4 and wide.tol == heads.WIDE_LOGISTIC_TOL
    wide.fit(X, y)
    info = solver_info(wide)
    assert info["solver_tol"] == heads.WIDE_LOGISTIC_TOL and info["n_iter"] < info["max_iter"]
    # converged: the gradient tolerance is met, so a much tighter one barely moves the solution
    tight = linear_head("classification", "l2", 1e3, wide=True).set_params(tol=1e-9).fit(X, y)
    assert np.abs(wide.decision_function(X) - tight.decision_function(X)).max() < 1e-2


def test_warm_starts_change_speed_not_the_answer(monkeypatch):
    X, y = _weak_imbalanced(seed=1)
    grid = heads.WIDE_C_GRID
    make = lambda c: linear_head("classification", "l2", c, wide=True)  # noqa: E731
    warm = select_and_fit(make, grid, X, y, "classification", 0, tiebreak=True)
    monkeypatch.setattr(heads, "warm_from", lambda m, prev: m)
    cold = select_and_fit(make, grid, X, y, "classification", 0, tiebreak=True)
    assert warm.param == cold.param
    assert np.abs(warm.model.decision_function(X) - cold.model.decision_function(X)).max() < 1e-2


def test_the_audit_counts_path_fits_stopped_by_the_limit():
    X, y = _weak_imbalanced(seed=2)
    grid = heads.WIDE_C_GRID
    ok = select_and_fit(lambda c: linear_head("classification", "l2", c, wide=True), grid, X, y, "classification", 0,
                        tiebreak=True)
    info = solver_info(ok.model)
    assert info["path_n_capped"] == 0 and info["path_n_iter_max"] < info["max_iter"] == heads.WIDE_LOGISTIC_MAX_ITER
    # a limit too low for every fit: the refit and all nine validation fits are reported as stopped by it
    short = select_and_fit(lambda c: linear_head("classification", "l2", c, wide=True).set_params(max_iter=2), grid,
                           X, y, "classification", 0, tiebreak=True)
    info = solver_info(short.model)
    assert info["n_iter"] == info["max_iter"] == 2 and info["path_n_capped"] == len(grid)


def test_kernel_rows_carry_the_path_audit():
    from sklearn.datasets import make_blobs

    from cbc import data
    from cbc.methods import FeatureCache, run_method

    X, y = make_blobs(300, centers=3, n_features=4, random_state=0)
    sp_ = data.split_dataset(data.Dataset("blobs", "classification", X.astype(np.float32), y, "easy", "test", "none"), 0)
    r = run_method("rff_l2", sp_, 0, FeatureCache(), wide=True)
    assert r["path_n_capped"] == 0 and 0 < r["path_n_iter_max"] < r["max_iter"]


def test_tabpfn_outside_its_feature_range_is_missing_not_imputed():
    from cbc import data
    from cbc.methods import TABPFN_MAX_FEATURES, FeatureCache, run_method

    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, TABPFN_MAX_FEATURES + 1)).astype(np.float32)
    sp_ = data.split_dataset(data.Dataset("wide", "classification", X, (X[:, 0] > 0).astype(int), "x", "test", "none"), 0)
    r = run_method("tabpfn", sp_, 0, FeatureCache())
    assert np.isnan(r["score"]) and r["skipped"] == f"{TABPFN_MAX_FEATURES + 1} features"


def test_no_warm_start_at_the_v5_tolerance():
    X, y = _weak_imbalanced()
    prev = linear_head("classification", "l2", 1.0, wide=True).fit(X, y)
    assert not warm_from(linear_head("classification", "l2", 10.0), prev).warm_start  # v1-v5 fits stay cold
    assert warm_from(linear_head("classification", "l2", 10.0, wide=True), prev).warm_start
    assert solver_info(Ridge()) == {}


# ------------------------------------------------------------------------------------------------ ridge path


@pytest.mark.parametrize("p", [40, 400])  # n > p and p > n
def test_ridge_path_matches_sklearn(p):
    X, y = _reg_data(p=p)
    fit_idx, val_idx = np.arange(240), np.arange(240, 300)
    alphas = [1e-2, 1.0, 100.0]
    scores = ridge_val_scores(X, y, fit_idx, val_idx, alphas)
    for a, s in zip(alphas, scores):
        m = Ridge(alpha=a).fit(X[fit_idx].astype(np.float64), y[fit_idx])
        yv = y[val_idx]
        r2 = 1 - ((yv - m.predict(X[val_idx])) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
        assert s == pytest.approx(r2, abs=1e-8)


def test_fit_ridge_matches_sklearn_and_sparse():
    import scipy.sparse as sp

    X, y = _reg_data()
    m = fit_ridge(X, y, 3.0)
    ref = Ridge(alpha=3.0).fit(X.astype(np.float64), y)
    assert np.allclose(m.predict(X), ref.predict(X), atol=1e-8)
    ms = fit_ridge(sp.csr_matrix(X), y, 3.0)
    assert np.allclose(ms.predict(sp.csr_matrix(X)), ref.predict(X), atol=1e-8)


def test_select_ridge_path_picks_a_grid_value():
    X, y = _reg_data()
    grid = [1e-3, 1e-1, 10.0, 1e3, 1e5]
    sel = select_ridge_path(X, y, grid, seed=0)
    assert sel.param in grid
    assert np.isfinite(sel.val_score)
    assert sel.model.predict(X[:5]).shape == (5,)


def test_edge_of():
    g = [1, 10, 100]
    assert edge_of(1, g) == "low" and edge_of(100, g) == "high" and edge_of(10, g) is None


# ------------------------------------------------------------------------------------------------ statistics


def test_sign_test_and_hodges_lehmann():
    d = np.array([1.0, 2.0, 0.5, 3.0, -0.2, 1.5, 0.8, 2.2, 0.1, 1.1])
    assert stats.sign_test(d) == pytest.approx(0.0215, abs=1e-3)  # 9 of 10 positive
    est, lo, hi = stats.hodges_lehmann(d)
    i, j = np.triu_indices(len(d))
    assert est == pytest.approx(np.median((d[i] + d[j]) / 2))
    assert lo <= est <= hi and lo > 0  # the interval excludes 0, as the Wilcoxon test does at 5%


def test_hodges_lehmann_coverage():
    """The exact interval covers the true centre at least 95% of the time for a symmetric law."""
    rng = np.random.default_rng(1)
    hits, n = 0, 2000
    for _ in range(n):
        d = rng.standard_t(3, 15) + 0.4
        _, lo, hi = stats.hodges_lehmann(d)
        hits += lo <= 0.4 <= hi
    assert hits / n >= 0.94  # nominal 0.95; the binomial SE at n = 2000 is 0.005


def test_bayes_signed_rank():
    big = stats.bayes_signed_rank(np.full(20, 3.0), rope=0.5, n_samples=2000)
    assert big["better"] > 0.99
    small = stats.bayes_signed_rank(np.random.default_rng(0).normal(0, 0.05, 30), rope=0.5, n_samples=2000)
    assert small["rope"] > 0.99
    p = stats.bayes_signed_rank(np.linspace(-1, 2, 12), rope=0.5, n_samples=2000)
    assert sum(p.values()) == pytest.approx(1.0)


def test_random_effects():
    y, se = np.array([1.0, 1.2, 0.8, 1.1]), np.array([0.2, 0.2, 0.2, 0.2])
    r = stats.random_effects(y, se)
    assert r["mu"] == pytest.approx(y.mean()) and r["tau"] == pytest.approx(0.0)
    assert r["lo"] < r["mu"] < r["hi"] and r["p"] < 1e-3
    het = stats.random_effects(np.array([-2.0, 2.0, -1.5, 1.5]), se)
    assert het["tau"] > 1.0 and het["p"] > 0.5


# ------------------------------------------------------------------------------------------------ calibration


def test_brier_and_ece():
    y = np.array([0, 1, 1, 0])
    perfect = np.eye(2)[y]
    assert metrics.brier(y, perfect) == pytest.approx(0.0)
    assert metrics.ece(y, perfect) == pytest.approx(0.0)
    flat = np.full((4, 2), 0.5)
    assert metrics.brier(y, flat) == pytest.approx(0.5)  # sum over classes of 0.25
    assert metrics.ece(y, flat) == pytest.approx(0.0)    # 50% confident, 50% right


# ------------------------------------------------------------------------------------------------ theory checks


def test_triangle_code_scale_equivariance():
    """Lemma 1: t(aRx + b; aRC + b) = a t(x; C)."""
    rng = np.random.default_rng(0)
    X, C = rng.standard_normal((50, 6)), rng.standard_normal((9, 6))
    R = np.linalg.qr(rng.standard_normal((6, 6)))[0]
    a, b = 3.7, rng.standard_normal(6)

    def dist(A, B):
        return np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)

    t = triangle(dist(X, C))
    t2 = triangle(dist(a * X @ R.T + b, a * C @ R.T + b))
    assert np.allclose(t2, a * t)
    assert np.allclose(t2 / t2.max(), t / t.max())  # the per-block max scaling makes it invariant


def test_whitening_ignores_duplicated_landmarks():
    """Proposition 3: a Nystrom ridge fit depends on the landmarks only through their span."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((200, 3))
    y = np.sin(X[:, 0]) + 0.1 * rng.standard_normal(200)
    L = X[:12]

    def nys(L):
        K = np.exp(-np.linalg.norm(L[:, None] - L[None], axis=2) ** 2)
        w, V = np.linalg.eigh(K)
        keep = w > 1e-10 * w.max()
        Kih = (V[:, keep] / np.sqrt(w[keep])) @ V[:, keep].T  # (K^+)^{1/2}
        return np.exp(-np.linalg.norm(X[:, None] - L[None], axis=2) ** 2) @ Kih

    Z1, Z2 = nys(L), nys(np.vstack([L, L[:5], L[:5]]))  # some landmarks three times
    p1 = Ridge(alpha=1.0).fit(Z1, y).predict(Z1)
    p2 = Ridge(alpha=1.0).fit(Z2, y).predict(Z2)
    assert np.allclose(p1, p2, atol=1e-6)
    # an unwhitened code does change: duplicated columns lower the penalty there
    U1 = np.exp(-np.linalg.norm(X[:, None] - L[None], axis=2) ** 2)
    U2 = np.exp(-np.linalg.norm(X[:, None] - np.vstack([L, L[:5], L[:5]])[None], axis=2) ** 2)
    assert not np.allclose(Ridge(alpha=1.0).fit(U1, y).predict(U1), Ridge(alpha=1.0).fit(U2, y).predict(U2), atol=1e-3)


def test_median_triangle_switches_on_half_the_centres():
    rng = np.random.default_rng(0)
    for k in (8, 9):
        D = rng.random((40, k))
        on = (triangle(D, "median") > 0).sum(1)
        assert (on == k // 2).all()  # strictly below the median: k/2 for even k, (k-1)/2 for odd k
    D = np.array([[1.0, 2.0, 3.0, 100.0]])  # one far centre pulls the mean (26.5) up, not the median (2.5)
    assert (triangle(D) > 0).sum() == 3 and (triangle(D, "median") > 0).sum() == 2
    assert np.allclose(triangle(D, "mean"), triangle(D))
    with pytest.raises(ValueError):
        triangle(D, "mode")


def test_tri_threshold_mean_arm_is_the_e14_triangle_code():
    """The study's mean arm must be E14's triangle code, so the two studies share their centres and code."""
    from cbc.experiments import soft_random, tri_threshold

    rng = np.random.default_rng(1)
    C, Ztr, Zte = rng.standard_normal((16, 5)), rng.standard_normal((60, 5)), rng.standard_normal((20, 5))
    for a, b in zip(tri_threshold._code("mean", C, Ztr, Zte), soft_random._tri_code(C, Ztr, Zte)):
        assert np.array_equal(a, b)
    a, _ = tri_threshold._code("median", C, Ztr, Zte)
    assert a.max() == pytest.approx(1.0) and ((a > 0).sum(1) == 8).all()


def test_restart_arms_run_from_random_points_to_full_kmeans():
    """E19: k-means on k points returns those points, so the subsample dial starts at random centres."""
    from cbc.experiments import restarts

    rng = np.random.default_rng(0)
    Z = rng.standard_normal((400, 4)).astype(np.float32)
    C = restarts._kmeans(Z[:16], 16, 0, rng)
    assert np.allclose(np.sort(C, axis=0), np.sort(Z[:16], axis=0), atol=1e-5)
    arms = restarts.centre_sets(Z, [8, 16], rng)
    assert all(len(v) == restarts.DRAWS for k, v in arms.items() if k.endswith("@4"))
    assert arms["one-random"][0][0].shape == arms["one-learned"][0][0].shape == (100, 4)


def test_budget_compares_one_set_of_each_size():
    """E21: repeated single sets in both arms, with matched columns and no size above a quarter of the rows."""
    from cbc.experiments import budget

    rows = budget.run({"dataset": "iris", "seed": 0}, {"budget": {"wide": True}})
    got = sorted((r["variant"], r["repeat"]) for r in rows)
    assert got == sorted((f"{a}-8", r) for a in ("random", "learned") for r in range(budget.REPEATS))  # 120 rows: k = 8 only
    assert all(r["n_features"] == r["k"] <= r["n_train"] // 4 for r in rows)


def test_label_efficiency_gives_the_read_out_only_the_labelled_rows(monkeypatch):
    """The clusterings see every training input, the read-out only the labelled subset (a stale cache key broke this:
    the read-out then got the code of all 120 training rows against 60 labels)."""
    from cbc import stack
    from cbc.experiments import label_efficiency

    fitted, fit = [], stack.ClusterStackFeaturizer.fit

    def counting_fit(self, X, *a, **k):
        fitted.append(len(X))
        return fit(self, X, *a, **k)

    monkeypatch.setattr(stack.ClusterStackFeaturizer, "fit", counting_fit)
    rows = label_efficiency.run({"dataset": "iris", "fraction": 0.5, "seed": 0},
                                {"label_efficiency": {"methods": ["scf_l2"]}})
    assert len(rows) == 1 and rows[0]["n_labelled"] == 60 and rows[0]["score"] > 0.6
    assert fitted == [120]  # one bank, fitted on every training input and not refitted on the labelled rows


def test_triangle_kernel_bias_falls_like_one_over_k():
    """Proposition 2(iii) on a smooth law: the bias of the k-cell kernel falls faster than 1/sqrt(k)."""
    rng = np.random.default_rng(2)
    ref = rng.standard_normal((3000, 3))
    X = rng.standard_normal((40, 3))
    D = np.linalg.norm(X[:, None] - ref[None], axis=2)
    S = np.maximum(D.mean(1, keepdims=True) - D, 0)
    KQ = S @ S.T / len(ref)
    bias = []
    for k in (8, 64):
        R = 4000
        acc = np.zeros_like(KQ)
        for _ in range(R):
            T = triangle(D[:, rng.integers(0, len(ref), k)])
            acc += T @ T.T / k
        bias.append(np.linalg.norm(acc / R - KQ))
    assert bias[1] < bias[0] / 8 ** 0.5 * 0.8  # well below the 1/sqrt(k) curve (8x the cells)


# ------------------------------------------------------------------------------------------------ reporting


def test_split_wide_replaces_only_rerun_rows():
    from cbc.report_v6 import split_wide

    df = pd.DataFrame([
        {"dataset": "a", "seed": 0, "method": "rsc_l2", "score": 0.1},
        {"dataset": "a", "seed": 0, "method": "rsc_l2", "score": 0.2, "grid": "wide"},
        {"dataset": "a", "seed": 0, "method": "hgb", "score": 0.3},
        {"dataset": "a", "seed": 1, "method": "rsc_l2", "score": 0.4},
    ])
    main, narrow = split_wide(df)
    assert sorted(main["score"]) == [0.2, 0.3, 0.4]
    assert list(narrow["score"]) == [0.1]


def test_edge_row():
    from cbc.report_v6 import _edge_row

    assert _edge_row({"task": "classification", "grid": "wide", "method": "rsc_l2", "param": 1e4})["pen"] == "weak"
    assert _edge_row({"task": "regression", "grid": "wide", "method": "rsc_l2", "param": 1e-3})["pen"] == "weak"
    assert _edge_row({"task": "regression", "method": "rsc_l2", "param": 10.0})["pen"] is None
    e = _edge_row({"task": "classification", "method": "nystrom_l2", "param": [0.4, 1.0], "d": 10})  # 4 / d, C
    assert e["bw"] is True and e["pen"] is None
    # wider than 64 inputs: Nystrom's grid was built in the 64-d clustering space, RFF's on the raw inputs
    assert _edge_row({"task": "classification", "method": "nystrom_l2", "param": [0.25 / 64, 1.0], "d": 108})["bw"]
    assert not _edge_row({"task": "classification", "method": "nystrom_l2", "param": [1 / 64, 1.0], "d": 108})["bw"]
    assert _edge_row({"task": "classification", "method": "rff_l2", "param": [4 / 108, 1.0], "d": 108})["bw"]
    e = _edge_row({"task": "classification", "grid": "wide", "method": "nystrom_l2", "param": [0.3, 1e-4],
                   "gamma_index": 3, "n_gammas": 7})
    assert e["bw"] is False and e["pen"] == "strong"


def test_pair_stats_and_family():
    from cbc.report_v6 import pair_stats, planned_family

    rng = np.random.default_rng(0)
    idx = [f"d{i}" for i in range(12)]
    mean = pd.DataFrame({"a": rng.uniform(0.6, 0.9, 12)}, index=idx)
    mean["b"] = mean["a"] - 0.01
    s = pair_stats(mean, None, "a", "b", idx)
    assert s["wtl"] == "12/0/0" and s["hl"] == pytest.approx(1.0) and s["p_sign"] < 0.001
    fam = planned_family(mean, None, [("a", "b"), ("b", "a")], idx)
    assert fam[("a", "b")]["p_sign_holm"] >= fam[("a", "b")]["p_sign"]


def test_centre_law_prices_variation():
    """Lemma (centre law): under Q' = r Q the RKHS norm of f = int s g dQ is min int g^2 / r dQ, so mass makes
    variation cheap. Finite check: m centres with weights p (Q) and p' = r p (Q'), norms from the Gram matrices."""
    rng = np.random.default_rng(0)
    m, n, d = 12, 200, 3
    C, X = rng.standard_normal((m, d)), rng.standard_normal((n, d))
    dist = np.linalg.norm(X[:, None] - C[None], axis=2)
    S = np.maximum(dist.mean(1, keepdims=True) - dist, 0.0)  # n x m profile, mu fixed (not re-estimated under Q')
    p = rng.dirichlet(np.ones(m))
    r = rng.uniform(0.3, 3.0, m)
    r /= (r * p).sum()  # dQ'/dQ, so that Q' is a probability law
    g = rng.standard_normal(m)
    f = S @ (p * g)
    assert np.linalg.matrix_rank(S) == m  # the representer is unique, so the norm is its price

    def rkhs_sq(w):
        K = S @ np.diag(w) @ S.T
        return float(f @ np.linalg.pinv(K, rcond=1e-10) @ f)

    assert rkhs_sq(p) == pytest.approx(float((p * g**2).sum()), rel=1e-5)
    assert rkhs_sq(p * r) == pytest.approx(float((p * g**2 / r).sum()), rel=1e-5)


def test_chunked_predict_matches_whole():
    from sklearn.linear_model import LogisticRegression

    from cbc.methods import _ChunkedPredict

    X, y = _weak_imbalanced(n=500, p=20)
    m = LogisticRegression().fit(X, y)
    c = _ChunkedPredict(m, rows=7)
    assert np.array_equal(c.predict(X), m.predict(X)) and np.allclose(c.predict_proba(X), m.predict_proba(X))
    assert list(c.classes_) == list(m.classes_)
    # labels and probabilities of the same rows cost one pass of the model, not two
    calls = []
    c = _ChunkedPredict(m, rows=7)
    c.model = type("Spy", (), {"classes_": m.classes_,
                               "predict_proba": lambda self, A: calls.append(1) or m.predict_proba(A)})()
    c.predict(X), c.predict_proba(X)
    assert len(calls) == -(-len(X) // 7)


def test_p_values_print_at_two_significant_figures_with_trailing_zeros():
    from cbc.report_v6 import _fmt_p

    assert _fmt_p(0.01) == "0.010"
    assert _fmt_p(0.0074) == "0.0074"
    assert _fmt_p(0.27) == "0.27"


def test_the_verdict_follows_the_preregistered_rule():
    """A difference needs Holm sign p < 0.05 with the HL estimate on the winning side; equivalence needs
    P(equivalent) >= 0.95 and the HL interval inside half a point; anything else is 'no difference shown'."""
    from cbc.report_v6 import verdict

    base = {"w": 17, "l": 3, "hl": 0.8, "hl_lo": 0.4, "hl_hi": 1.2, "p_sign_holm": 0.01,
            "bayes": {"better": 0.9, "rope": 0.1, "worse": 0.0}}
    assert verdict(base, "rsc_l2", "kmtri_l2") == "RTC better"
    assert verdict({**base, "w": 3, "l": 17, "hl": -0.8}, "rsc_l2", "kmtri_l2") == "LTC better"
    # significant count but the typical difference points the other way: not a difference
    assert verdict({**base, "hl": -0.1}) == "no difference shown"
    assert verdict({**base, "p_sign_holm": 0.07}) == "no difference shown"
    eq = {**base, "p_sign_holm": 0.6, "hl": 0.05, "hl_lo": -0.2, "hl_hi": 0.3,
          "bayes": {"better": 0.02, "rope": 0.96, "worse": 0.02}}
    assert verdict(eq) == "practically equivalent"
    assert verdict({**eq, "hl_hi": 0.6}) == "no difference shown"


def test_protocol_flips_name_the_datasets_whose_outcome_changed():
    from cbc.report_v6 import protocol_flips

    old = pd.Series({"iris": -2.0, "spirals": -0.1, "dow_jones": -0.4, "black_friday": 0.2, "wine": 1.0})
    new = pd.Series({"iris": 0.7, "spirals": 0.0, "dow_jones": 0.0, "black_friday": -0.3, "wine": 1.0})
    f = {(a, b): names for a, b, names in protocol_flips(old, new)}
    assert f[("Loss", "Win")] == "Iris"
    assert f[("Loss", "Tie")] == "Two spirals and Dow Jones"
    assert f[("Win", "Loss")] == "Black Friday"
    assert f[("Tie", "Win")] == "none"


def test_the_convergence_audit_tolerates_a_run_without_wide_fits(tmp_path):
    """A smoke run has no wide-grid logistic fits and no archive: the audit writes nothing instead of crashing."""
    from cbc.report_v6 import convergence_audit

    out = {}
    convergence_audit(pd.DataFrame({"n_iter": pd.Series([], dtype=float), "max_iter": pd.Series([], dtype=float)}),
                      out, tmp_path / "archive" / "v6_cap5000")
    assert "conv" not in out and out["conv_old"]["files"] == 0


def test_the_protocol_decomposition_is_skipped_without_its_archive(tmp_path, capsys):
    from cbc.report_v6 import protocol_decomposition

    df = pd.DataFrame({"dataset": ["iris"], "method": ["rsc_l2"], "seed": [0], "score": [0.9], "grid": ["wide"]})
    out = {}
    protocol_decomposition(df, df.drop(columns="grid"), [("rsc_l2", "kmtri_l2")], tmp_path, out, tmp_path / "none")
    assert "proto" not in out and "skipped" in capsys.readouterr().out


def test_a_part_still_running_is_left_out_not_averaged_over_fewer_seeds():
    from cbc.report_v6 import complete_seeds

    df = pd.DataFrame({"dataset": ["a"] * 4, "method": ["rsc_l2"] * 3 + ["tabicl"], "seed": [0, 1, 2, 0],
                       "score": [0.9, 0.8, 0.85, 0.99]})
    kept = complete_seeds(df)
    assert set(kept["method"]) == {"rsc_l2"} and len(kept) == 3


def test_a_wide_rerun_half_done_is_left_out_not_mixed_with_v5_seeds():
    from cbc.report_v6 import complete_seeds

    df = pd.DataFrame({"dataset": ["a"] * 6, "method": ["scf_l2"] * 3 + ["rsc_l2"] * 3, "seed": [0, 1, 2] * 2,
                       "grid": ["wide", None, None, "wide", "wide", "wide"], "score": [0.9] * 6})
    assert set(complete_seeds(df)["method"]) == {"rsc_l2"}


def test_one_stray_extra_seed_drops_only_its_own_method():
    from cbc.report_v6 import complete_seeds

    df = pd.DataFrame({"dataset": ["a"] * 10, "method": ["x"] * 3 + ["y"] * 3 + ["z"] * 4,
                       "seed": [0, 1, 2] * 2 + [0, 1, 2, 3], "score": [0.5] * 10})
    assert set(complete_seeds(df)["method"]) == {"x", "y"}


def test_the_usual_seed_count_is_counted_per_method_not_per_row():
    """Three 3-seed methods outnumber two 5-seed ones, though the latter have more rows."""
    from cbc.report_v6 import complete_seeds

    df = pd.DataFrame({"dataset": ["a"] * 19, "method": list("xxxyyyzzz") + list("uuuuuvvvvv"),
                       "seed": [0, 1, 2] * 3 + [0, 1, 2, 3, 4] * 2, "score": [0.5] * 19})
    assert set(complete_seeds(df)["method"]) == {"x", "y", "z"}


def test_old_protocol_rows_are_judged_against_the_full_seed_count():
    """A wide rerun done for one seed of five: its replaced v5 row is one seed, and is dropped too."""
    from cbc.report_v6 import complete_seeds, split_wide, usual_seeds

    rows = [{"dataset": "a", "method": m, "seed": s, "score": 0.5, "grid": None} for m in ("x", "y") for s in range(5)]
    rows.append({"dataset": "a", "method": "x", "seed": 0, "score": 0.6, "grid": "wide"})
    df, narrow = split_wide(pd.DataFrame(rows))
    usual = usual_seeds(df)
    assert set(complete_seeds(df, usual)["method"]) == {"y"} and complete_seeds(narrow, usual).empty


def test_flips_to_lose_a_verdict():
    """17-3 and 17-4 in a family of five: how many datasets must change sides before Holm's sign test lets go."""
    counts = {("a", "b"): (17, 3), ("a", "c"): (18, 3), ("a", "d"): (15, 6), ("a", "e"): (4, 17), ("f", "g"): (1, 8)}
    fam = {q: {"w": w, "l": m, "p_sign": stats.sign_test([1] * w + [-1] * m)} for q, (w, m) in counts.items()}
    assert [report_v6.flips_to_lose(fam, q) for q in (("a", "b"), ("a", "c"), ("a", "e"))] == [2, 2, 1]
    assert report_v6.flips_to_lose(fam, ("a", "d")) == 0  # it has no verdict to lose
