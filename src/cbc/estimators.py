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
PENALTIES = ("l2", "l1", "en")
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
        if self.penalty not in PENALTIES:
            raise ValueError(f"penalty must be one of {PENALTIES}, got {self.penalty!r}")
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
                # re-weighted classes: select C on balanced accuracy, so selection agrees with the weighting
                metric = "balanced_accuracy" if isinstance(self._class_weight, str) else None
                sel = select_and_fit(make, grid, F, y, self._task, seed, metric=metric)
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
        """The design matrix the read-out sees: stacked codes (+ raw / gated / crossed blocks).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        scipy.sparse.csr_matrix of shape (n_samples, n_columns), float32
            Column blocks are described by ``groups_``.
        """
        check_is_fitted(self, "head_")
        X = validate_data(self, X, dtype=np.float32, reset=False)
        return self._design(np.clip(self.scaler_.transform(X), -20, 20).astype(np.float32))

    def attribution(self) -> list[dict]:
        """Share of |coefficient| mass and active cells per partition block (family, k).

        Returns
        -------
        list of dict
            One dict per entry of ``groups_``, with keys ``family``, ``k``, ``tag``, ``mass`` (share of the
            summed absolute coefficients, over all classes; the shares add up to 1), ``nnz`` (columns with a
            non-zero coefficient for some class) and ``width`` (number of columns).
        """
        check_is_fitted(self, "head_")
        return coef_attribution(self.head_, self.groups_)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = False
        return tags


class StackedClusterClassifier(ClassifierMixin, _StackedCluster):
    """Classification by stacked clustering.

    The inputs are standardised, a bank of clusterings is fit on ``X`` alone (``y`` is never used to build
    features), every point is encoded by the cells it falls in, and a penalised logistic regression is fit
    on that sparse code. The model is a linear probe on an unsupervised representation.

    Parameters
    ----------
    bank : None, "default", "extended", "random-triangle" or dict, default=None
        Clustering bank, ``{family: kwargs}`` with keys from :data:`cbc.encoders.FAMILIES`.
        ``None`` or ``"default"``: the paper's eight-family bank (:data:`cbc.stack.DEFAULT_BANK`).
        ``"extended"``: that bank plus per-feature bins (``"marginal"``) and k-means on random triples of
        original features (``"subspace"``) (:data:`cbc.stack.EXTENDED_BANK`). ``"random-triangle"``: no clustering
        at all, triangle codes around training points drawn at random, 4 draws at each k in 8, 32, 128,
        512 (:data:`cbc.stack.RANDOM_TRIANGLE_BANK`; RTC in the paper). A dict is used as given.
    features : {"local", "raw", "code"}, default="local"
        ``"code"``: stacked cluster codes only (SCF). ``"raw"``: also the standardised inputs (divided by 3).
        ``"local"``: also a cluster-gated linear term, i.e. a separate linear model in each cell of the
        k-means partition whose k is closest to 32.
    penalty : {"l2", "l1", "en"}, default="l2"
        Read-out penalty: ``"l2"`` (lbfgs, multinomial), ``"l1"`` (liblinear, one-vs-rest when there are more
        than two classes; zeroes out whole cells and so shows which clusterings matter) or ``"en"`` (elastic
        net with ``l1_ratio=0.5``, saga). Any other value raises ``ValueError``.
    strength : "auto" or float, default="auto"
        Inverse regularisation C of the logistic read-out. ``"auto"`` picks C from
        ``[0.01, 0.1, 1, 10, 100]`` by accuracy on an inner 80/20 stratified validation split of the
        training data, then refits on all of it.
    granularity : float or list of float, default=1.0
        Multiplies every clustering's number of cells (0.5 halves each k, 2 doubles it; HDBSCAN's minimum
        cluster size is divided instead, and ``"marginal"`` bins are unchanged). A list is tried in turn
        and the scale with the best inner-validation score is kept (``granularity_``).
    crossed : bool, default=False
        Add the pairwise intersections of coarse hard partitions (at most 32 cells) from different
        families, which lets the read-out express interactions between partitions.
    pca_dim : int or None, default=64
        When the input has more than ``pca_dim`` columns, the clusterings (except the axis-aware
        ``"marginal"`` and ``"subspace"`` families) run in a PCA space of this dimension. ``None``: never.
    random_state : int, RandomState or None, default=0
        Seeds both the clusterings and the read-out. ``None`` or a ``RandomState`` draws one integer seed.
    class_weight : None, "balanced" or dict, default=None
        Class weights in the read-out's loss; ``"balanced"`` gives every class the same total weight.
        With ``"balanced"`` and ``strength="auto"``, C is selected by balanced accuracy, so selection agrees
        with the weights; a dict keeps plain accuracy. Dict keys are the original class labels.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen in ``fit``.
    label_encoder_ : LabelEncoder
        Maps the labels to ``0 .. n_classes - 1`` for the read-out.
    scaler_ : StandardScaler
        Standardises the inputs; standardised values are clipped to [-20, 20].
    featurizer_ : ClusterStackFeaturizer
        The fitted clustering bank (at the selected granularity).
    head_ : estimator
        The fitted linear read-out (``LogisticRegression`` or, for ``penalty="l1"``, a liblinear wrapper).
    strength_ : float
        The C that was used (selected or given).
    granularity_ : float
        The granularity that was used (selected from the list, or the single value given).
    groups_ : list of dict
        One entry per column block of :meth:`codes`: ``{"family", "k", "tag", "start", "stop"}``.
    gate_ : dict or None
        The k-means block that gates the local linear term. Only set when ``features="local"``.
    crossed_ : Crossed
        The fitted pairwise intersections. Only set when ``crossed=True``.
    n_features_in_ : int
        Number of input features.

    See Also
    --------
    StackedClusterRegressor : the same model with a ridge, lasso or elastic-net read-out.
    cbc.stack.ClusterStackFeaturizer : the unsupervised code on its own, as a transformer.

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> from cbc import StackedClusterClassifier
    >>> X, y = load_iris(return_X_y=True)
    >>> clf = StackedClusterClassifier(random_state=0).fit(X, y)
    >>> clf.predict(X[:2])
    array([0, 0])
    """

    _task = "classification"

    def __init__(self, bank=None, features="local", penalty="l2", strength="auto", granularity=1.0, crossed=False,
                 pca_dim=64, random_state=0, class_weight=None):
        super().__init__(bank=bank, features=features, penalty=penalty, strength=strength, granularity=granularity,
                         crossed=crossed, pca_dim=pca_dim, random_state=random_state)
        self.class_weight = class_weight

    @property
    def _class_weight(self):
        cw = self.class_weight
        if isinstance(cw, dict) and hasattr(self, "label_encoder_"):  # keys are user labels; the head sees 0..n-1
            known = set(self.label_encoder_.classes_.tolist())
            return {int(self.label_encoder_.transform([k])[0]): v for k, v in cw.items() if k in known}
        return cw

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float32)
        check_classification_targets(y)
        self.label_encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.label_encoder_.classes_
        return self._fit(X, self.label_encoder_.transform(y))

    def decision_function(self, X):
        """Linear scores of the read-out: shape (n_samples,) for two classes, else (n_samples, n_classes)."""
        F = self.codes(X)
        return self.head_.decision_function(F)

    def predict_proba(self, X):
        """Class probabilities, shape (n_samples, n_classes), columns ordered as ``classes_``."""
        F = self.codes(X)
        return self.head_.predict_proba(F)

    def predict(self, X):
        """Predicted class labels, in the original label type."""
        F = self.codes(X)
        return self.label_encoder_.inverse_transform(self.head_.predict(F))


class StackedClusterRegressor(RegressorMixin, _StackedCluster):
    """Regression by stacked clustering (ridge, lasso or elastic-net read-out on a standardised target).

    The inputs are standardised, a bank of clusterings is fit on ``X`` alone, every point is encoded by the
    cells it falls in, and a penalised linear regression is fit on that sparse code to ``(y - mean) / std``.
    Predictions are mapped back to the original scale of ``y``.

    Parameters
    ----------
    bank : None, "default", "extended", "random-triangle" or dict, default=None
        Clustering bank, ``{family: kwargs}`` with keys from :data:`cbc.encoders.FAMILIES`.
        ``None`` or ``"default"``: :data:`cbc.stack.DEFAULT_BANK`. ``"extended"``:
        :data:`cbc.stack.EXTENDED_BANK` (adds ``"marginal"`` and ``"subspace"``). ``"random-triangle"``:
        :data:`cbc.stack.RANDOM_TRIANGLE_BANK` (triangle codes around random training points). A dict is used as given.
    features : {"local", "raw", "code"}, default="local"
        ``"code"``: stacked cluster codes only. ``"raw"``: also the standardised inputs (divided by 3).
        ``"local"``: also a separate linear model in each cell of the k-means partition whose k is
        closest to 32.
    penalty : {"l2", "l1", "en"}, default="l2"
        Read-out: ``Ridge`` (``"l2"``), ``Lasso`` (``"l1"``) or ``ElasticNet`` with ``l1_ratio=0.5``
        (``"en"``). Any other value raises ``ValueError``.
    strength : "auto" or float, default="auto"
        Penalty weight alpha, on the standardised target. ``"auto"`` picks alpha by R^2 on an inner 80/20
        validation split of the training data, from ``[0.1, 1, 10, 100, 1000]`` for ``"l2"`` and
        ``[1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]`` otherwise, then refits on all of it.
    granularity : float or list of float, default=1.0
        Multiplies every clustering's number of cells (HDBSCAN's minimum cluster size is divided instead,
        and ``"marginal"`` bins are unchanged). A list is tried in turn and the scale with the best
        inner-validation score is kept (``granularity_``).
    crossed : bool, default=False
        Add the pairwise intersections of coarse hard partitions (at most 32 cells) from different families.
    pca_dim : int or None, default=64
        When the input has more than ``pca_dim`` columns, the clusterings (except ``"marginal"`` and
        ``"subspace"``) run in a PCA space of this dimension. ``None``: never.
    random_state : int, RandomState or None, default=0
        Seeds both the clusterings and the read-out. ``None`` or a ``RandomState`` draws one integer seed.

    Attributes
    ----------
    y_mean_, y_std_ : float
        Mean and standard deviation of the training target (``y_std_`` is 1.0 when ``y`` is constant).
    scaler_ : StandardScaler
        Standardises the inputs; standardised values are clipped to [-20, 20].
    featurizer_ : ClusterStackFeaturizer
        The fitted clustering bank (at the selected granularity).
    head_ : estimator
        The fitted ``Ridge``, ``Lasso`` or ``ElasticNet``.
    strength_ : float
        The alpha that was used (selected or given).
    granularity_ : float
        The granularity that was used.
    groups_ : list of dict
        One entry per column block of :meth:`codes`: ``{"family", "k", "tag", "start", "stop"}``.
    gate_ : dict or None
        The k-means block that gates the local linear term. Only set when ``features="local"``.
    crossed_ : Crossed
        The fitted pairwise intersections. Only set when ``crossed=True``.
    n_features_in_ : int
        Number of input features.

    See Also
    --------
    StackedClusterClassifier : the same model with a logistic read-out.
    """

    _task = "regression"

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float32, y_numeric=True)
        y = np.asarray(y, dtype=np.float64)
        self.y_mean_, self.y_std_ = float(y.mean()), float(y.std() or 1.0)
        return self._fit(X, (y - self.y_mean_) / self.y_std_)

    def predict(self, X):
        """Predicted targets, on the original scale of ``y``."""
        F = self.codes(X)
        return self.head_.predict(F) * self.y_std_ + self.y_mean_
