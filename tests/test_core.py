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
}
HARD = {"kmeans", "bisecting", "ward", "spectral", "hdbscan", "birch", "rp-kmeans"}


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
        if g["family"] in ("gmm", "kmeans-tri"):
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


@pytest.mark.parametrize("method", ["scf_l2", "scf_l1", "scf_raw_l2", "scf_local_l2", "linear_l2", "kmeans_l2", "rff_l2", "knn"])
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
