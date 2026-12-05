"""Dataset registry, loading, preprocessing and deterministic splitting.

Every dataset is returned as a :class:`Dataset` with dense ``float32`` features
that are *already numerically encoded* (categoricals one-hot encoded, missing
values imputed) but **not** standardized: standardization is fit on the
training split only, inside :func:`split_dataset`.

Remote datasets are fetched once from OpenML / scikit-learn mirrors and cached
under ``$CBC_DATA_HOME`` (default ``./data``). A SHA-256 fingerprint of the
processed arrays is recorded so that silent upstream changes are detected.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import datasets as skd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

DATA_HOME = Path(os.environ.get("CBC_DATA_HOME", Path.cwd() / "data"))


@dataclass
class Dataset:
    name: str
    task: str  # "classification" | "regression"
    X: np.ndarray
    y: np.ndarray
    difficulty: str  # "easy" | "hard"
    source: str
    citation: str
    meta: dict = field(default_factory=dict)

    @property
    def n_classes(self) -> int:
        return len(np.unique(self.y)) if self.task == "classification" else 0

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.X).tobytes())
        h.update(np.ascontiguousarray(self.y).tobytes())
        return h.hexdigest()[:16]


@dataclass
class Split:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    task: str
    y_mean: float = 0.0
    y_std: float = 1.0


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _frame_to_numeric(df: pd.DataFrame) -> np.ndarray:
    """One-hot encode categoricals, median-impute numerics."""
    df = df.copy()
    cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    num_cols = [c for c in df.columns if c not in cat_cols]
    parts = []
    if num_cols:
        num = df[num_cols].astype(float)
        num = num.fillna(num.median())
        parts.append(num.to_numpy())
    if cat_cols:
        cat = df[cat_cols].astype(str).fillna("NA")
        parts.append(pd.get_dummies(cat, drop_first=False).to_numpy(dtype=float))
    return np.hstack(parts).astype(np.float32)


def _openml(data_id: int):
    return skd.fetch_openml(
        data_id=data_id, as_frame=True, data_home=str(DATA_HOME / "openml"), parser="auto"
    )


def _openml_parquet(data_id: int, target: str):
    """Fallback for datasets whose ARFF endpoint is gone: OpenML's parquet mirror."""
    import urllib.request

    path = DATA_HOME / "openml" / f"dataset_{data_id}.pq"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://openml.org/datasets/{data_id // 10000:04d}/{data_id}/dataset_{data_id}.pq"
        urllib.request.urlretrieve(url, path)
    df = pd.read_parquet(path)
    return df.drop(columns=[target]), df[target]


def _subsample(X, y, max_n, seed=12345, stratify=True):
    if max_n is None or len(y) <= max_n:
        return X, y
    strat = y if stratify else None
    X, _, y, _ = train_test_split(X, y, train_size=max_n, random_state=seed, stratify=strat)
    return X, y


def _encode_labels(y) -> np.ndarray:
    return LabelEncoder().fit_transform(np.asarray(y).astype(str)).astype(np.int64)


# --------------------------------------------------------------------------- #
# loaders (each returns X, y)
# --------------------------------------------------------------------------- #


def _iris():
    d = skd.load_iris()
    return d.data, d.target


def _wine():
    d = skd.load_wine()
    return d.data, d.target


def _breast_cancer():
    d = skd.load_breast_cancer()
    return d.data, d.target


def _digits():
    d = skd.load_digits()
    return d.data, d.target


def _spirals(n=6000, noise=0.25, turns=2.5, seed=0):
    """Two interleaved Archimedean spirals: linearly hopeless, locally simple."""
    rng = np.random.default_rng(seed)
    t = np.sqrt(rng.uniform(0, 1, n // 2)) * turns * 2 * np.pi
    a = np.c_[t * np.cos(t), t * np.sin(t)] / (turns * 2 * np.pi) * 3
    b = -a
    X = np.vstack([a, b]) + rng.normal(0, noise / 3, size=(n, 2))
    y = np.r_[np.zeros(n // 2), np.ones(n // 2)].astype(int)
    return X, y


def _phoneme():
    d = _openml(1489)
    return _frame_to_numeric(d.data), _encode_labels(d.target)


def _letter():
    d = _openml(6)
    return _frame_to_numeric(d.data), _encode_labels(d.target)


def _adult():
    d = _openml(1590)
    return _frame_to_numeric(d.data), _encode_labels(d.target)


def _higgs():
    d = _openml(23512)
    df = d.data
    mask = ~df.isna().any(axis=1) & ~pd.isna(d.target)
    return _frame_to_numeric(df[mask]), _encode_labels(d.target[mask])


def _covertype():
    d = skd.fetch_covtype(data_home=str(DATA_HOME / "sklearn"))
    return d.data, _encode_labels(d.target)


def _fashion_mnist():
    d = _openml(40996)
    X = d.data.to_numpy(dtype=np.float32) / 255.0
    return X, _encode_labels(d.target)


def _diabetes():
    d = skd.load_diabetes()
    return d.data, d.target


def _friedman1():
    return skd.make_friedman1(n_samples=5000, n_features=10, noise=1.0, random_state=0)


def _california():
    d = skd.fetch_california_housing(data_home=str(DATA_HOME / "sklearn"))
    return d.data, d.target


def _kin8nm():
    d = _openml(189)
    return _frame_to_numeric(d.data), d.target.to_numpy(dtype=float)


def _superconduct():
    X, y = _openml_parquet(44148, "criticaltemp")
    return _frame_to_numeric(X), y.to_numpy(dtype=float)


def _year():
    X, y = _openml_parquet(44027, "year")
    return _frame_to_numeric(X), y.to_numpy(dtype=float)


@dataclass
class Spec:
    loader: Callable
    task: str
    difficulty: str
    source: str
    citation: str
    max_n: int | None = None


REGISTRY: dict[str, Spec] = {
    # ---------------- classification: easy
    "iris": Spec(_iris, "classification", "easy", "sklearn", "fisher1936iris"),
    "wine": Spec(_wine, "classification", "easy", "sklearn", "aeberhard1992wine"),
    "breast_cancer": Spec(_breast_cancer, "classification", "easy", "sklearn", "street1993nuclear"),
    "digits": Spec(_digits, "classification", "easy", "sklearn", "alpaydin1998digits"),
    "spirals": Spec(_spirals, "classification", "easy", "synthetic", "lang1988learning"),
    # ---------------- classification: hard
    "phoneme": Spec(_phoneme, "classification", "hard", "OpenML 1489", "elena1995phoneme"),
    "letter": Spec(_letter, "classification", "hard", "OpenML 6", "frey1991letter"),
    "adult": Spec(_adult, "classification", "hard", "OpenML 1590", "kohavi1996scaling", 50_000),
    "higgs": Spec(_higgs, "classification", "hard", "OpenML 23512", "baldi2014searching", 50_000),
    "covertype": Spec(_covertype, "classification", "hard", "UCI via sklearn", "blackard1999comparative", 50_000),
    "fashion_mnist": Spec(_fashion_mnist, "classification", "hard", "OpenML 40996", "xiao2017fashion", 50_000),
    # ---------------- regression: easy
    "diabetes": Spec(_diabetes, "regression", "easy", "sklearn", "efron2004least"),
    "friedman1": Spec(_friedman1, "regression", "easy", "synthetic", "friedman1991multivariate"),
    # ---------------- regression: hard
    "kin8nm": Spec(_kin8nm, "regression", "hard", "OpenML 189", "rasmussen1996delve"),
    "california": Spec(_california, "regression", "hard", "StatLib via sklearn", "pace1997sparse"),
    "superconduct": Spec(_superconduct, "regression", "hard", "OpenML 44148", "hamidieh2018data"),
    "year": Spec(_year, "regression", "hard", "OpenML 44027", "bertin2011million", 50_000),
}


def load(name: str, max_n: int | None = "default") -> Dataset:
    spec = REGISTRY[name]
    if max_n == "default":
        max_n = spec.max_n
    cache = DATA_HOME / "processed" / f"{name}_{max_n}.npz"
    if cache.exists():
        z = np.load(cache)
        X, y = z["X"], z["y"]
    else:
        X, y = spec.loader()
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        y = y.astype(np.int64) if spec.task == "classification" else y.astype(np.float64)
        X, y = _subsample(X, y, max_n, stratify=spec.task == "classification")
        # drop constant columns
        keep = X.std(axis=0) > 0
        X = np.ascontiguousarray(X[:, keep])
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, X=X, y=y)
    return Dataset(
        name=name,
        task=spec.task,
        X=X,
        y=y,
        difficulty=spec.difficulty,
        source=spec.source,
        citation=spec.citation,
        meta={"n": int(X.shape[0]), "d": int(X.shape[1]), "max_n": max_n},
    )


def split_dataset(ds: Dataset, seed: int, test_size: float = 0.2) -> Split:
    """Deterministic stratified split + train-only standardization."""
    strat = ds.y if ds.task == "classification" else None
    Xtr, Xte, ytr, yte = train_test_split(
        ds.X, ds.y, test_size=test_size, random_state=seed, stratify=strat
    )
    sc = StandardScaler().fit(Xtr)
    Xtr = sc.transform(Xtr).astype(np.float32)
    Xte = np.clip(sc.transform(Xte), -20, 20).astype(np.float32)
    if ds.task == "regression":
        m, s = float(ytr.mean()), float(ytr.std() or 1.0)
        return Split(Xtr, Xte, (ytr - m) / s, (yte - m) / s, ds.task, m, s)
    return Split(Xtr, Xte, ytr, yte, ds.task)
