"""scikit-learn estimators for stacked cluster features.

    from cbc import StackedClusterClassifier
    clf = StackedClusterClassifier(random_state=0).fit(X_train, y_train)
    clf.predict_proba(X_test)
    clf.attribution()          # share of |coef| mass per clustering family and granularity

Both estimators standardise the inputs, fit the clustering bank on X alone (labels are never used to
build features), and fit a penalised linear read-out on the stacked code: the whole model is a
*linear probe* on an unsupervised representation. ``strength="auto"`` picks the read-out's C (or
alpha) on an inner validation split, the protocol used for every method in the paper.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from .combine import Crossed, hard_labels
from .encoders import gated_block
from .heads import coef_attribution, default_grid, linear_head, select_and_fit
from .stack import ClusterStackFeaturizer, resolve_bank, scale_bank

FEATURES = ("code", "raw", "local")
SOFT = ("kmeans-tri", "gmm")
AXIS = ("marginal", "subspace")  # per-feature partitions: too many to cross pairwise


class _StackedCluster(BaseEstimator):
    _task = ""

    def __init__(self, bank=None, features="local", penalty="l2", strength="auto", granularity=1.0, crossed=False,
                 pca_dim=64, random_state=0):
        self.bank = bank
        self.features = features
        self.penalty = penalty
        self.strength = strength
        self.granularity = granularity
        self.crossed = crossed
        self.pca_dim = pca_dim
        self.random_state = random_state

    _class_weight = None  # the classifier overrides this with its class_weight parameter

    # -------------------------------------------------------------- features
    def _design(self, Xs, fit=False):
        f = self.featurizer_
        F = f.transform(Xs)
        groups = list(f.groups_)
        mats = [F]
        width = F.shape[1]

        def add(M, family, k, tag):
            nonlocal width
            mats.append(sp.csr_matrix(M, dtype=np.float32))
            groups.append({"family": family, "k": k, "tag": tag, "start": width, "stop": width + M.shape[1]})
            width += M.shape[1]

        if self.features in ("raw", "local"):
            add(Xs / 3.0, "raw", 0, "raw")
        if self.features == "local":
            if fit:
                km = [g for g in f.groups_ if g["family"] == "kmeans"]
                self.gate_ = min(km, key=lambda g: abs(g["k"] - 32)) if km else None
            g = self.gate_
            if g is not None:
                k = g["stop"] - g["start"]
                lab = np.asarray(F[:, g["start"]:g["stop"]].argmax(axis=1)).ravel()
                add(gated_block(lab, k, f._space(Xs)), "gated", k, f"gated:k={k}")
        if self.crossed:
            coarse = lambda g: g["family"] not in SOFT + AXIS and 0 < g["k"] <= 32
            labels = hard_labels(F, f.groups_, coarse)
            if fit:
                self.crossed_ = Crossed().fit(labels, {g["tag"]: g["family"] for g in f.groups_ if coarse(g)})
            for tag, M in self.crossed_.transform(labels):
                add(M, "crossed", M.shape[1], tag)
        if fit:
            self.groups_ = groups
        return sp.hstack(mats, format="csr", dtype=np.float32)

    def _fit(self, X, y):
        if self.features not in FEATURES:
            raise ValueError(f"features must be one of {FEATURES}, got {self.features!r}")
        # one integer seed for the featurizer and the read-out; None or a RandomState draws it, as sklearn does
        rs = self.random_state
        seed = int(rs) if isinstance(rs, (int, np.integer)) else int(check_random_state(rs).randint(2**31 - 1))
        self.scaler_ = StandardScaler().fit(X)
        Xs = np.clip(self.scaler_.transform(X), -20, 20).astype(np.float32)  # same as codes()
        bank = resolve_bank(self.bank)
        scales = list(np.atleast_1d(self.granularity).astype(float))
        if not scales or min(scales) <= 0:
            raise ValueError(f"granularity must be a positive number or a list of them, got {self.granularity!r}")
        make = lambda p: linear_head(self._task, self.penalty, p, seed, class_weight=self._class_weight)  # noqa: E731
        fixed = self.strength != "auto"
        grid = [float(self.strength)] if fixed else default_grid(self._task, self.penalty)
        best = None
        for s in scales:  # several scales: keep the one with the best inner-validation score
            self.featurizer_ = ClusterStackFeaturizer(scale_bank(bank, s), pca_dim=self.pca_dim,
                                                      random_state=seed).fit(Xs)
            F = self._design(Xs, fit=True)
            if fixed and len(scales) == 1:
                cand = (np.inf, make(grid[0]).fit(F, y), grid[0])
            else:
                sel = select_and_fit(make, grid, F, y, self._task, seed)
                cand = (sel.val_score, sel.model, sel.param)
            state = {k: getattr(self, k) for k in ("featurizer_", "groups_", "gate_", "crossed_") if hasattr(self, k)}
            if best is None or cand[0] > best[0]:
                best = (*cand, s, state)
        _, self.head_, self.strength_, self.granularity_, state = best
        for k, v in state.items():
            setattr(self, k, v)
        self.strength_ = float(self.strength_)
        return self

    def codes(self, X):
        """The design matrix the read-out sees: stacked codes (+ raw / gated / crossed blocks)."""
        check_is_fitted(self, "head_")
        X = validate_data(self, X, dtype=np.float32, reset=False)
        return self._design(np.clip(self.scaler_.transform(X), -20, 20).astype(np.float32))

    def attribution(self) -> list[dict]:
        """Share of |coefficient| mass and active cells per partition block (family, k)."""
        check_is_fitted(self, "head_")
        return coef_attribution(self.head_, self.groups_)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = False
        return tags


class StackedClusterClassifier(ClassifierMixin, _StackedCluster):
    """Classification by stacked clustering.

    Parameters
    ----------
    bank : None, "default", "extended" or dict
        Clustering bank, ``{family: kwargs}``. ``None`` / ``"default"`` = the paper's eight-family bank;
        ``"extended"`` adds per-feature bins and k-means on random feature triples.
    features : {"local", "raw", "code"}
        ``"code"``: stacked cluster codes only (SCF). ``"raw"``: also the standardised inputs.
        ``"local"`` (default): also a cluster-gated linear term, i.e. a linear model per coarse cell.
    penalty : {"l2", "l1"}
        Read-out penalty. ``"l1"`` selects which clusterings and granularities matter.
    strength : "auto" or float
        Inverse regularisation C; ``"auto"`` selects it on an inner 80/20 validation split.
    granularity : float or list of float
        Multiplies every clustering's number of cells (0.5 halves each k). A list is tried in turn and
        the scale with the best inner-validation score is kept (``granularity_``).
    crossed : bool
        Add pairwise intersections of coarse partitions from different families (interactions).
    pca_dim : int or None
        Clustering runs in a PCA space of this dimension when the input is wider.
    random_state : int, RandomState or None
        Seeds both the clusterings and the read-out.
    class_weight : None, "balanced" or dict
        Class weights in the read-out's loss; "balanced" gives every class the same total weight.
    """

    _task = "classification"

    def __init__(self, bank=None, features="local", penalty="l2", strength="auto", granularity=1.0, crossed=False,
                 pca_dim=64, random_state=0, class_weight=None):
        super().__init__(bank=bank, features=features, penalty=penalty, strength=strength, granularity=granularity,
                         crossed=crossed, pca_dim=pca_dim, random_state=random_state)
        self.class_weight = class_weight

    @property
    def _class_weight(self):
        return self.class_weight

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float32)
        check_classification_targets(y)
        self.label_encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.label_encoder_.classes_
        return self._fit(X, self.label_encoder_.transform(y))

    def decision_function(self, X):
        F = self.codes(X)
        return self.head_.decision_function(F)

    def predict_proba(self, X):
        F = self.codes(X)
        return self.head_.predict_proba(F)

    def predict(self, X):
        F = self.codes(X)
        return self.label_encoder_.inverse_transform(self.head_.predict(F))


class StackedClusterRegressor(RegressorMixin, _StackedCluster):
    """Regression by stacked clustering (ridge or lasso read-out on a standardised target).

    Parameters are those of :class:`StackedClusterClassifier`; ``strength`` is the penalty alpha.
    """

    _task = "regression"

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float32, y_numeric=True)
        y = np.asarray(y, dtype=np.float64)
        self.y_mean_, self.y_std_ = float(y.mean()), float(y.std() or 1.0)
        return self._fit(X, (y - self.y_mean_) / self.y_std_)

    def predict(self, X):
        F = self.codes(X)
        return self.head_.predict(F) * self.y_std_ + self.y_mean_
