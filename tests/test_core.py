import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs, make_moons

from cbc import data, stats
from cbc.encoders import FAMILIES, onehot, triangle
from cbc.heads import linear_head, select_and_fit
from cbc.methods import FeatureCache, gated_block, run_method
from cbc.runner import task_key
from cbc.stack import ClusterStackFeaturizer, cap_bank

SMALL_BANK = {
    "kmeans": {"ks": [4, 16], "encoding": "both"},
    "bisecting": {"ks": [8]},
    "gmm": {"ks": [4]},
    "ward": {"ks": [6, 12]},
    "spectral": {"ks": [6]},
    "hdbscan": {"min_cluster_sizes": [10]},
    "birch": {"ks": [8]},
    "rp-kmeans": {"k": 8, "n_members": 2, "dim": 1},
    "random-voronoi": {"ks": [8], "n_draws": 2, "encoding": "both"},
    "random-trees": {"ks": [8], "n_draws": 2},
    "marginal": {"k": 4},
    "subspace": {"k": 6, "n_members": 2, "dim": 2},
}
HARD = {"kmeans", "bisecting", "ward", "spectral", "hdbscan", "birch", "rp-kmeans", "random-voronoi", "random-trees",
        "marginal", "subspace"}


@pytest.fixture(scope="module")
def moons():
    X, y = make_moons(600, noise=0.2, random_state=0)
    return X.astype(np.float32), y


@pytest.fixture(scope="module")
def fitted(moons):
    X, _ = moons
    f = ClusterStackFeaturizer(SMALL_BANK, pca_dim=None, random_state=0).fit(X)
    return f, f.transform(X)


def test_onehot_and_triangle():
    M = onehot(np.array([0, 2, 1, 2]), 3).toarray()
    assert M.shape == (4, 3) and (M.sum(1) == 1).all() and M[1, 2] == 1
    t = triangle(np.array([[1.0, 2.0, 3.0]]))
    assert np.allclose(t, [[1.0, 0.0, 0.0]])


def test_every_family_is_registered():
    assert set(SMALL_BANK) == set(FAMILIES)


def test_groups_tile_columns(fitted):
    f, F = fitted
    stops = [g["start"] for g in f.groups_] + [F.shape[1]]
    assert stops[0] == 0
    assert all(g["stop"] == s for g, s in zip(f.groups_, stops[1:]))


def test_hard_blocks_are_one_hot(fitted):
    f, F = fitted
    for g in f.groups_:
        if g["family"] in HARD:
            B = F[:, g["start"]:g["stop"]].toarray()
            assert np.allclose(B.sum(1), 1.0), g["tag"]


def test_soft_blocks_are_bounded(fitted):
    f, F = fitted
    for g in f.groups_:
        if g["family"] in ("gmm", "kmeans-tri", "random-voronoi-tri"):
            B = F[:, g["start"]:g["stop"]].toarray()
            assert B.min() >= -1e-6 and B.max() <= 1 + 1e-5


def test_cluster_kernel_equals_coassociation(fitted):
    """Proposition 1: Phi Phi^T counts the partitions in which two points share a cell."""
    f, F = fitted
    hard = [g for g in f.groups_ if g["family"] in HARD]
    idx = np.arange(0, 600, 37)
    labels = np.stack([np.asarray(F[idx, g["start"]:g["stop"]].argmax(1)).ravel() for g in hard])
    co = (labels[:, :, None] == labels[:, None, :]).sum(0)
    import scipy.sparse as sp

    Fh = sp.hstack([F[:, g["start"]:g["stop"]] for g in hard]).tocsr()[idx]
    K = (Fh @ Fh.T).toarray()
    assert np.array_equal(K.astype(int), co)
    assert np.all(np.linalg.eigvalsh(K) > -1e-8)  # PSD


def test_determinism(moons):
    X, _ = moons
    a = ClusterStackFeaturizer(SMALL_BANK, pca_dim=None, random_state=3).fit_transform(X)
    b = ClusterStackFeaturizer(SMALL_BANK, pca_dim=None, random_state=3).fit_transform(X)
    # hard (0/1) codes match exactly under this tolerance; soft codes may differ by float32 rounding in threaded BLAS distances
    assert np.allclose(a.toarray(), b.toarray(), atol=1e-5)


def test_out_of_sample_transform(fitted):
    f, F = fitted
    Xn = np.random.default_rng(0).normal(size=(50, 2)).astype(np.float32)
    assert f.transform(Xn).shape == (50, F.shape[1])


def test_cap_bank_drops_too_fine_levels():
    b = cap_bank({"kmeans": {"ks": [8, 32, 512]}, "rp-kmeans": {"k": 64}}, n_train=100)
    assert b["kmeans"]["ks"] == [8] and b["rp-kmeans"]["k"] == 25


def test_scf_beats_linear_on_moons(moons, fitted):
    X, y = moons
    _, F = fitted
    lin = linear_head("classification", "l2", 1.0).fit(X[:400], y[:400]).score(X[400:], y[400:])
    scf = linear_head("classification", "l2", 1.0).fit(F[:400], y[:400]).score(F[400:], y[400:])
    assert scf > lin + 0.03


def test_select_and_fit_returns_grid_member(moons):
    X, y = moons
    sel = select_and_fit(lambda c: linear_head("classification", "l2", c), [0.01, 1.0], X, y, "classification", 0)
    assert sel.param in (0.01, 1.0) and sel.n_fits == 3


def test_gated_block_layout():
    G = gated_block(np.array([0, 1]), 2, np.array([[3.0, 6.0], [9.0, 12.0]])).toarray()
    assert np.allclose(G, [[1, 2, 0, 0], [0, 0, 3, 4]])


def test_split_is_deterministic_and_standardised():
    ds = data.load("iris")
    a, b = data.split_dataset(ds, 1), data.split_dataset(ds, 1)
    assert np.array_equal(a.X_test, b.X_test)
    assert np.allclose(a.X_train.mean(0), 0, atol=1e-5)


@pytest.mark.parametrize("method", ["scf_l2", "scf_l1", "scf_raw_l2", "scf_local_l2", "linear_l2", "kmeans_l2", "rff_l2", "knn",
                                    "svm_rbf", "scf_svm", "mlp"])
def test_methods_run_on_blobs(method):
    X, y = make_blobs(300, centers=3, n_features=4, random_state=0)
    ds = data.Dataset("blobs", "classification", X.astype(np.float32), y, "easy", "test", "none")
    sp_ = data.split_dataset(ds, 0)
    r = run_method(method, sp_, 0, FeatureCache(bank=SMALL_BANK))
    assert 0.5 < r["score"] <= 1.0


def test_nemenyi_cd_matches_demsar_table():
    # Demsar (2006), Table 5: q_0.05 = 2.728 for k = 5  =>  CD = 2.728 * sqrt(5*6 / (6*10))
    assert stats.nemenyi_cd(5, 10) == pytest.approx(2.728 * np.sqrt(0.5), rel=2e-3)


def test_wilcoxon_table_shape():
    t = pd.DataFrame({"a": [0.9, 0.8, 0.7, 0.95], "b": [0.85, 0.7, 0.72, 0.9], "c": [0.5, 0.6, 0.6, 0.7]})
    w = stats.wilcoxon_vs(t, "a")
    assert set(w["method"]) == {"b", "c"} and (w["p_holm"] >= w["p"]).all()


def test_task_key_is_stable():
    assert task_key({"seed": 1, "dataset": "x"}) == "dataset=x__seed=1"


def test_auc_metric_drives_selection_and_score():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(800, 4)).astype(np.float32)
    y = (X[:, 0] + 0.5 * rng.normal(size=800) > 1.4).astype(int)  # ~10% positives
    ds = data.Dataset("imb", "classification", X, y, "hard", "test", "none", metric="auc")
    sp_ = data.split_dataset(ds, 0)
    assert sp_.metric == "auc"
    for m in ("linear_l2", "svm_rbf"):  # svm_rbf has no predict_proba: AUC uses the decision function
        r = run_method(m, sp_, 0, FeatureCache(bank=SMALL_BANK))
        assert r["metric"] == "auc" and r["score"] == r["auc"] and 0.8 < r["score"] <= 1.0


def test_consensus_distance_is_coassociation(fitted):
    """||Phi(x) - Phi(x')||^2 = 2 (M - k(x, x')) for hard codes, so k-means on codes clusters by co-association."""
    import scipy.sparse as sp

    f, F = fitted
    hard = [g for g in f.groups_ if g["family"] in HARD]
    H = sp.hstack([F[:, g["start"]:g["stop"]] for g in hard]).tocsr()[:40].toarray()
    K = H @ H.T
    D = ((H[:, None, :] - H[None, :, :]) ** 2).sum(-1)
    assert np.allclose(D, 2 * (len(hard) - K))


def test_crossed_cells_refine_both_partitions():
    from cbc.combine import Crossed

    a, b = np.array([0, 0, 1, 1, 2]), np.array([0, 1, 0, 1, 1])
    cr = Crossed().fit({"a": a, "b": b}, {"a": "kmeans", "b": "ward"})
    (tag, M), = cr.transform({"a": a, "b": b})
    assert M.shape == (5, 5) and np.allclose(M.toarray().sum(1), 1)
    (_, Mt), = cr.transform({"a": np.array([2]), "b": np.array([0])})  # unseen combination
    assert Mt.nnz == 0


def test_crossed_keys_do_not_collide_and_respect_max_k():
    from cbc.combine import Crossed

    a, b = np.array([0, 1, 1]), np.array([5000, 0, 4999])
    cr = Crossed(max_k=10**6).fit({"a": a, "b": b}, {"a": "kmeans", "b": "ward"})
    (_, M), = cr.transform({"a": a, "b": b})
    assert M.shape[1] == 3  # (0,5000), (1,0), (1,4999) stay distinct
    assert Crossed(max_k=8).fit({"a": a, "b": b}, {"a": "kmeans", "b": "ward"}).pairs == []


def test_auc_score_is_nan_on_one_class_test_split():
    from sklearn.linear_model import LogisticRegression

    from cbc.metrics import full_metrics

    X = np.random.default_rng(0).normal(size=(20, 2))
    m = LogisticRegression().fit(X, np.arange(20) % 2)
    assert np.isnan(full_metrics("classification", np.zeros(20, int), m, X, metric="auc")["score"])


def test_benchmark_skips_parts_with_no_configured_methods():
    from cbc.experiments import benchmark

    t = benchmark.tasks({"benchmark": {"datasets": ["iris"], "seeds": [0], "seeds_small": [0],
                                       "methods": ["linear_l2"]}})
    assert {task_key(x) for x in t} == {"dataset=iris__seed=0"}


def test_estimator_accepts_random_state_instance(moons):
    from cbc import StackedClusterClassifier

    X, y = moons
    a = StackedClusterClassifier(random_state=np.random.RandomState(0), strength=1.0).fit(X[:200], y[:200])
    assert a.predict(X[:5]).shape == (5,)


def test_split_imputes_from_training_rows_only():
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    X = np.arange(40, dtype=np.float32).reshape(20, 2)
    X[::3, 1] = np.nan
    sp = data.split_dataset(data.Dataset("t", "regression", X, np.arange(20.0), "easy", "", ""), 0)
    Xtr, Xte = train_test_split(X, test_size=0.2, random_state=0)
    med = np.nanmedian(Xtr, axis=0)  # training rows only
    Xtr, Xte = np.where(np.isnan(Xtr), med, Xtr), np.where(np.isnan(Xte), med, Xte)
    sc = StandardScaler().fit(Xtr)
    assert np.allclose(sp.X_train, sc.transform(Xtr), atol=1e-5)
    assert np.allclose(sp.X_test, sc.transform(Xte), atol=1e-5)


def test_l1_classifier_has_decision_function(moons):
    from cbc import StackedClusterClassifier

    X, y = moons
    m = StackedClusterClassifier(penalty="l1", strength=1.0, random_state=0).fit(X[:200], y[:200])
    assert m.decision_function(X[:5]).shape == (5,)


def test_selection_survives_a_one_class_auc_fold():
    y = np.zeros(50, int)
    y[0] = 1  # too rare to stratify: the validation fold may hold one class only
    X = np.random.default_rng(0).normal(size=(50, 3))
    sel = select_and_fit(lambda p: linear_head("classification", "l2", p, 0), [0.1, 1.0], X, y,
                         "classification", 0, metric="auc")
    assert sel.param in (0.1, 1.0)


def test_benchmark_main_task_keys_unchanged():
    from cbc.experiments import benchmark

    t = benchmark.tasks({"benchmark": {"datasets": ["iris"], "seeds": [0], "seeds_small": [0]}})
    assert {task_key(x) for x in t} == {"dataset=iris__seed=0", "dataset=iris__part=extra__seed=0"}


def test_estimators_follow_the_sklearn_api(moons):
    from sklearn.base import clone
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer

    from cbc import StackedClusterClassifier, StackedClusterRegressor

    X, y = moons
    labels = np.where(y == 1, "pos", "neg")
    clf = StackedClusterClassifier(bank=SMALL_BANK, random_state=0).fit(X[:400], labels[:400])
    assert set(clf.predict(X[400:])) <= {"pos", "neg"} and clf.score(X[400:], labels[400:]) > 0.9
    assert np.allclose(clf.predict_proba(X[:5]).sum(1), 1)
    assert clf.codes(X[:5]).shape[0] == 5 and clf.strength_ in default_grid_c()
    assert abs(sum(a["mass"] for a in clf.attribution()) - 1) < 1e-6
    assert clone(clf).get_params() == clf.get_params()
    pipe = make_pipeline(FunctionTransformer(), StackedClusterClassifier(bank=SMALL_BANK, features="code", strength=1.0))
    assert cross_val_score(pipe, X, y, cv=2).mean() > 0.85
    reg = StackedClusterRegressor(bank=SMALL_BANK, penalty="l1", crossed=True, random_state=0)
    target = np.sin(3 * X[:, 0]) + X[:, 1]
    assert reg.fit(X[:400], target[:400]).score(X[400:], target[400:]) > 0.8


def default_grid_c():
    from cbc.heads import C_GRID

    return C_GRID


# ----------------------------------------------------------------------------------------- v3


def test_marginal_bins_are_monotone_one_hot_partitions_of_each_feature():
    from cbc.encoders import MarginalEncoder

    rng = np.random.default_rng(0)
    X = np.c_[rng.normal(size=500), rng.integers(0, 2, 500), rng.uniform(size=500)].astype(np.float32)
    enc = MarginalEncoder(k=5).fit(X, rng)
    assert list(enc.cols) == [0, 2]  # the 0/1 column is already a partition and is skipped
    for b, j in zip(enc.transform(X), enc.cols):
        M = b.matrix.toarray()
        assert (M.sum(1) == 1).all() and M.shape[1] == 5
        cell = M.argmax(1)
        order = np.argsort(X[:, j])
        assert (np.diff(cell[order]) >= 0).all()  # cells are intervals of the feature


def test_subspace_members_see_only_a_few_raw_features():
    from cbc.encoders import AxisSubspaceEncoder

    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 6)).astype(np.float32)
    enc = AxisSubspaceEncoder(k=8, n_members=3, dim=2).fit(X, rng)
    assert all(len(S) == 2 for _, S, _ in enc.members)
    X2 = X.copy()
    used = set(np.concatenate([S for _, S, _ in enc.members]))
    unused = [j for j in range(6) if j not in used]
    X2[:, unused] = 99.0  # features no member uses cannot move any point's cell
    assert all((a.matrix != b.matrix).nnz == 0 for a, b in zip(enc.transform(X), enc.transform(X2)))


def test_extended_bank_reproduces_the_default_code(moons):
    from cbc.stack import DEFAULT_BANK, EXTENDED_BANK

    X, _ = moons
    small = {k: v for k, v in SMALL_BANK.items() if k in ("kmeans", "ward", "gmm")}
    ext = {**small, "marginal": {"k": 4}, "subspace": {"k": 6, "n_members": 2, "dim": 2}}
    F0 = ClusterStackFeaturizer(small, pca_dim=None, random_state=3).fit_transform(X)
    f1 = ClusterStackFeaturizer(ext, pca_dim=None, random_state=3).fit(X)
    F1 = f1.transform(X)
    assert np.allclose(F1[:, :F0.shape[1]].toarray(), F0.toarray(), atol=1e-5)  # soft codes: float noise only
    assert list(EXTENDED_BANK)[:len(DEFAULT_BANK)] == list(DEFAULT_BANK)


def test_scale_bank_multiplies_cells_and_divides_min_cluster_size():
    from cbc.stack import DEFAULT_BANK, scale_bank

    b = scale_bank(DEFAULT_BANK, 0.5)
    assert b["kmeans"]["ks"] == [4, 16, 64, 256] and b["rp-kmeans"]["k"] == 32
    assert b["hdbscan"]["min_cluster_sizes"] == [20, 80]
    assert scale_bank(DEFAULT_BANK, 1.0) == DEFAULT_BANK and DEFAULT_BANK["kmeans"]["ks"][0] == 8


def test_granularity_list_is_selected_on_validation(moons):
    from cbc import StackedClusterClassifier

    X, y = moons
    small = {"kmeans": {"ks": [4, 16]}, "ward": {"ks": [6]}}
    clf = StackedClusterClassifier(bank=small, features="code", granularity=[0.5, 2.0], random_state=0).fit(X, y)
    assert clf.granularity_ in (0.5, 2.0)
    want = [4 * clf.granularity_, 16 * clf.granularity_]
    assert sorted(g["k"] for g in clf.groups_ if g["family"] == "kmeans") == want
    assert clf.codes(X[:3]).shape[1] == clf.head_.coef_.shape[1]


def test_balanced_class_weight_raises_minority_recall():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 2)).astype(np.float32)
    y = (X[:, 0] + 0.8 * rng.normal(size=2000) > 1.6).astype(int)  # ~10% positives, overlapping classes
    for pen in ("l2", "l1"):
        plain = linear_head("classification", pen, 1.0, 0).fit(X, y)
        bal = linear_head("classification", pen, 1.0, 0, class_weight="balanced").fit(X, y)
        assert (bal.predict(X)[y == 1] == 1).mean() > (plain.predict(X)[y == 1] == 1).mean() + 0.2


def test_weighted_l1_one_vs_rest_matches_class_count():
    X, y = make_blobs(600, centers=3, random_state=0)
    m = linear_head("classification", "l1", 1.0, 0, class_weight="balanced").fit(X, y)
    assert m.coef_.shape == (3, 2) and np.allclose(m.predict_proba(X).sum(1), 1) and m.score(X, y) > 0.9


def test_v3_experiment_tasks():
    from cbc.experiments import balance, extensions, granularity

    cfg = {"benchmark": {"small": []}, "granularity": {"datasets": ["letter"], "seeds": [0, 1]},
           "extensions": {"datasets": ["iris", "letter"], "seeds": [0], "seeds_small": [0, 1]},
           "balance": {"datasets": ["adult"], "seeds": [2]}}
    assert len(granularity.tasks(cfg)) == 2 and len(balance.tasks(cfg)) == 1
    assert {task_key(t) for t in extensions.tasks(cfg)} == {"dataset=iris__seed=0", "dataset=iris__seed=1",
                                                           "dataset=letter__seed=0"}


def test_estimator_validates_penalty_and_balances_selection():
    from sklearn.datasets import make_classification

    from cbc import StackedClusterClassifier

    X, y = make_classification(n_samples=300, n_features=6, weights=[0.9, 0.1], random_state=0)
    bank = {"kmeans": {"ks": [8], "encoding": "both"}}
    with pytest.raises(ValueError):
        StackedClusterClassifier(bank=bank, penalty="L2").fit(X, y)
    clf = StackedClusterClassifier(bank=bank, class_weight="balanced").fit(X, y)
    assert clf.predict(X).mean() > 0.05  # re-weighted: the minority class is actually predicted


def test_class_weight_dict_uses_original_labels():
    from sklearn.datasets import make_classification

    from cbc import StackedClusterClassifier

    X, y = make_classification(n_samples=300, n_features=6, weights=[0.85, 0.15], random_state=1)
    labels = np.array(["neg", "pos"])[y]
    bank = {"kmeans": {"ks": [8], "encoding": "both"}}
    for pen in ("l2", "l1"):
        plain = StackedClusterClassifier(bank=bank, penalty=pen, strength=1.0).fit(X, labels)
        heavy = StackedClusterClassifier(bank=bank, penalty=pen, strength=1.0, class_weight={"pos": 10}).fit(X, labels)
        assert (heavy.predict(X) == "pos").sum() > (plain.predict(X) == "pos").sum()


def test_random_soft_bank_estimator():
    """bank="random-triangle" fits no clustering, gives dense soft codes and works with the gated local term."""
    from sklearn.datasets import make_moons

    from cbc import StackedClusterClassifier
    from cbc.stack import RANDOM_TRIANGLE_BANK, resolve_bank

    assert resolve_bank("random-triangle") is RANDOM_TRIANGLE_BANK
    X, y = make_moons(400, noise=0.2, random_state=0)
    for features in ("code", "local"):
        clf = StackedClusterClassifier(bank="random-triangle", features=features, random_state=0).fit(X, y)
        assert clf.score(X, y) > 0.9


def test_learned_triangle_bank_and_multitask_parts():
    from cbc.experiments import multitask
    from cbc.stack import BANKS, LEARNED_TRIANGLE_BANK, RANDOM_TRIANGLE_BANK

    km, rv = LEARNED_TRIANGLE_BANK["kmeans"], RANDOM_TRIANGLE_BANK["random-voronoi"]
    # the control must match RTC column for column: same ks, same number of centre sets, triangle codes only
    assert BANKS["learned-triangle"] is LEARNED_TRIANGLE_BANK
    assert km["ks"] == rv["ks"] and len(km["seeds"]) == rv["n_draws"] and km["encoding"] == "triangle"
    cfg = {"multitask": {"datasets": ["letter"], "seeds": [0], "parts": ["main", "kernels"]}}
    assert multitask.tasks(cfg) == [{"dataset": "letter", "seed": 0}, {"dataset": "letter", "seed": 0, "part": "kernels"}]


def test_group_lasso_selects_whole_blocks():
    """The group lasso keeps the informative blocks whole, drops the rest, and drops everything at lam_max."""
    from cbc.heads import GroupLasso

    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 60))
    groups = [{"start": 10 * i, "stop": 10 * i + 10} for i in range(6)]
    w = np.zeros(60)
    w[10:20] = rng.normal(size=10)
    y = X @ w + 0.1 * rng.normal(size=1500)
    m = GroupLasso(groups, "regression", 0.1).fit(X, y)
    assert set(np.flatnonzero(m.group_norms_ > 0)) == {1}
    assert np.all(m.W_[10:20] != 0)
    assert np.all(GroupLasso(groups, "regression", 1.0).fit(X, y).group_norms_ == 0)
    yc = (X @ w > 0).astype(int)
    c = GroupLasso(groups, "classification", 0.1).fit(X, yc)
    assert c.coef_.shape == (2, 60) and c.predict_proba(X).shape == (1500, 2)
    assert np.allclose(c.predict_proba(X).sum(1), 1) and (c.predict(X) == yc).mean() > 0.9
    assert set(np.flatnonzero(c.group_norms_ > 0)) == {1}


def test_v5_experiment_tasks_and_noise_columns():
    from cbc.experiments import append, noise, readouts

    cfg = {"noise": {"datasets": ["letter"], "seeds": [0, 1], "ratios": [0, 4]},
           "append": {"datasets": ["letter"], "seeds": [0]}, "readouts": {"datasets": ["kin8nm"], "seeds": [2]}}
    assert {task_key(t) for t in noise.tasks(cfg)} == {f"dataset=letter__ratio={r}__seed={s}" for r in (0, 4)
                                                        for s in (0, 1)}
    assert len(append.tasks(cfg)) == 1 and len(readouts.tasks(cfg)) == 1
    X = np.ones((10, 3), np.float32)
    split = data.Split(X_train=X, y_train=np.zeros(10), X_test=X[:4], y_test=np.zeros(4), task="regression",
                       metric="r2")
    noisy = noise.add_noise(split, 4, 0)
    assert noisy.X_train.shape == (10, 15) and noisy.X_test.shape == (4, 15)
    assert np.array_equal(noisy.X_train[:, :3], X) and noise.add_noise(split, 0, 0) is split


def test_elastic_net_mode_matches_sklearn_and_warm_starts_change_nothing():
    """groups="elementwise" is the elastic net: the same solution as scikit-learn's ElasticNet (same objective), and a
    warm-started grid reaches the same fits as cold starts."""
    from sklearn.linear_model import ElasticNet

    from cbc.heads import GroupLasso

    rng = np.random.default_rng(1)
    X = rng.normal(size=(800, 30))
    y = X[:, :5] @ rng.normal(size=5) + 0.3 * rng.normal(size=800)
    m = GroupLasso("elementwise", "regression", 0.05, l1_ratio=0.5, tol=1e-10, max_iter=20000).fit(X, y)
    ref = ElasticNet(alpha=0.05 * m.lam_max_, l1_ratio=0.5, tol=1e-12, max_iter=100000).fit(X, y)
    assert np.allclose(m.W_.ravel(), ref.coef_, atol=1e-5) and abs(m.intercept_[0] - ref.intercept_) < 1e-5
    warm: dict = {}
    groups = [{"start": 5 * i, "stop": 5 * i + 5} for i in range(6)]
    for r in (0.3, 0.1, 0.01):
        a = GroupLasso(groups, "regression", r, tol=1e-10, max_iter=20000, warm=warm).fit(X, y)
        b = GroupLasso(groups, "regression", r, tol=1e-10, max_iter=20000).fit(X, y)
        assert a.converged_ and np.allclose(a.W_, b.W_, atol=1e-6)
