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
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import datasets as skd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

DATA_HOME = Path(os.environ.get("CBC_DATA_HOME", Path.cwd() / "data"))
LARGE_N = 100_000  # row cap for the v3 large real-world datasets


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
    metric: str = ""  # primary score: "accuracy" | "auc" | "r2" (empty = task default)
    domain: str = "science"  # "science" | "business"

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
    metric: str = ""  # see Dataset.metric; every method on a dataset is selected and scored with it


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _frame_to_numeric(df: pd.DataFrame) -> np.ndarray:
    """One-hot encode categoricals; numeric NaNs are kept and imputed in ``split_dataset`` from the
    training split only, so test rows never shape preprocessing."""
    df = df.copy()
    cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    num_cols = [c for c in df.columns if c not in cat_cols]
    parts = []
    if num_cols:
        parts.append(df[num_cols].astype(float).to_numpy())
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


# ------------------------------------------------------------------ business data
# Real, public datasets from marketing, insurance (pricing and reserving), corporate
# finance (balance sheet / P&L ratios), audit, credit and equities. Leaky columns
# (known only after the outcome, or deterministic functions of the label) are dropped.


def _fetch(url: str, sub: str, name: str) -> Path:
    """Download once into $CBC_DATA_HOME/<sub>/<name>."""
    import urllib.request

    path = DATA_HOME / sub / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    return path


def _uci_zip(uci_id: int, slug: str):
    import zipfile

    p = _fetch(f"https://archive.ics.uci.edu/static/public/{uci_id}/{slug}.zip", "uci", f"{uci_id}.zip")
    return zipfile.ZipFile(p)


def _bank_marketing():
    """Moro et al. (2014). V12 is call duration, known only after the call: dropped, as the authors advise."""
    d = _openml(1461)
    return _frame_to_numeric(d.data.drop(columns=["V12"])), _encode_labels(d.target)


def _fremtpl():
    """French motor third-party liability (freMTPL2freq): does a policy report at least one claim?"""
    d = _openml(41214)
    df = d.data.copy()
    y = (df["ClaimNb"].astype(float) > 0).astype(int).to_numpy()
    df = df.drop(columns=["IDpol", "ClaimNb"])
    df["Density"] = np.log(df["Density"].astype(float))
    return _frame_to_numeric(df), y


CAS_LINES = {"ppauto": "B", "wkcomp": "D", "comauto": "C", "medmal": "F2", "othliab": "h1", "prodliab": "R1"}


def _cas_reserving():
    """CAS Loss Reserving Database (Meyers & Shi 2011): Schedule P triangles of US insurers, 1988-1997.

    One row per (company, line, accident year). Inputs: line, accident year, log net earned premium,
    ceded share, single-entity flag, and paid, incurred and bulk (IBNR) loss ratios at development
    lags 1-3. Target: the paid loss ratio at lag 10, i.e. the ultimate a reserving actuary projects.
    """
    frames = []
    for line, s in CAS_LINES.items():
        p = _fetch(f"https://www.casact.org/sites/default/files/2021-04/{line}_pos.csv", "cas", f"{line}_pos.csv")
        c = pd.read_csv(p)
        prem = c[f"EarnedPremNet_{s}"]
        c = c[prem > 0].copy()
        key = ["GRCODE", "AccidentYear"]
        wide = c.pivot_table(index=key, columns="DevelopmentLag",
                             values=[f"CumPaidLoss_{s}", f"IncurLoss_{s}", f"BulkLoss_{s}"], aggfunc="first")
        first = c[c.DevelopmentLag == 1].set_index(key)
        net = first[f"EarnedPremNet_{s}"].astype(float)
        df = pd.DataFrame(index=wide.index)
        df["line"] = line
        df["accident_year"] = df.index.get_level_values(1).astype(float)
        df["log_premium"] = np.log(net)
        df["ceded_share"] = (first[f"EarnedPremCeded_{s}"] / first[f"EarnedPremDIR_{s}"].replace(0, np.nan)).clip(-1, 2)
        df["single"] = first["Single"].astype(float)
        for lag in (1, 2, 3):
            df[f"paid_lr_{lag}"] = wide[(f"CumPaidLoss_{s}", lag)] / net
            df[f"incurred_lr_{lag}"] = wide[(f"IncurLoss_{s}", lag)] / net
            df[f"bulk_lr_{lag}"] = wide[(f"BulkLoss_{s}", lag)] / net
        df["y"] = wide[(f"CumPaidLoss_{s}", 10)] / net
        frames.append(df)
    df = pd.concat(frames).replace([np.inf, -np.inf], np.nan).dropna(subset=["y"])
    # premiums below $1m (data are in $000) give unstable ratios. Rows are filtered on inputs only:
    # filtering on the target would select test rows by their outcome.
    df = df[df["log_premium"] >= np.log(1000)]
    ratio_cols = [c for c in df.columns if c.endswith(("_1", "_2", "_3"))]
    df[ratio_cols] = df[ratio_cols].clip(-1, 5)
    y = df.pop("y").to_numpy(dtype=float)
    return _frame_to_numeric(df.reset_index(drop=True)), y


def _polish_bankruptcy():
    """Zieba et al. (2016): 64 balance-sheet and P&L ratios of Polish firms; bankrupt within the horizon?

    The five yearly files are pooled; the forecasting horizon (1-5 years) is an input.
    """
    from io import StringIO

    from scipy.io import arff

    z = _uci_zip(365, "polish+companies+bankruptcy+data")
    parts = []
    for yr in range(1, 6):
        raw, _ = arff.loadarff(StringIO(z.read(f"{yr}year.arff").decode("utf-8", "replace")))
        df = pd.DataFrame(raw)
        df["horizon"] = 6 - yr  # file k: data from year k, outcome after 6-k years
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    y = df.pop("class").astype(str).str.contains("1").astype(int).to_numpy()
    X = df.astype(float).replace([np.inf, -np.inf], np.nan)
    # ratios have extreme tails (division by near-zero denominators). A fixed signed log compresses them
    # without statistics computed over all rows, which would let the test split shape preprocessing.
    return _frame_to_numeric(np.sign(X) * np.log1p(X.abs())), y


def _taiwan_bankruptcy():
    """Liang et al. (2016): 95 financial ratios of Taiwanese listed companies, 1999-2009."""
    z = _uci_zip(572, "taiwanese+bankruptcy+prediction")
    df = pd.read_csv(z.open("data.csv"))
    y = df.pop("Bankrupt?").astype(int).to_numpy()
    return _frame_to_numeric(df), y


def _audit_risk():
    """Hooda et al. (2018): external-audit risk of Indian firms; is the firm high-risk (fraud-prone)?

    The audit-scoring columns (SCORE_*, *_score, Marks, Score) are weighted encodings used to assign
    the label, so only the raw audit findings are kept. Even so, Risk is a deterministic rule of these
    findings (Risk = 0 exactly when every banded score is at its minimum, i.e. Score == 2), so the task
    measures recovery of a banded scoring rule, not prediction of fraud. The paper says so.
    """
    z = _uci_zip(475, "audit+data")
    df = pd.read_csv(z.open("audit_data/trial.csv"))
    y = df.pop("Risk").astype(int).to_numpy()
    keep = ["Sector_score", "LOCATION_ID", "PARA_A", "PARA_B", "TOTAL", "numbers", "Money_Value", "District",
            "Loss", "History"]
    df = df[keep].copy()
    df["LOCATION_ID"] = df["LOCATION_ID"].astype(str)
    return _frame_to_numeric(df), y


def _credit_default():
    """Yeh & Lien (2009): default of credit-card clients in Taiwan (next month)."""
    X, y = _openml_parquet(42477, "y")
    return _frame_to_numeric(X.drop(columns=["id"])), y.astype(int).to_numpy()


def _dow_jones():
    """Brown et al. (2013): weekly Dow Jones stock data, 2011; will the stock rise next week (buy signal)?

    next_weeks_* columns and the target's own percent change are the outcome, so they are dropped.
    """
    z = _uci_zip(312, "dow+jones+index")
    df = pd.read_csv(z.open("dow_jones_index.data"))
    money = lambda c: df[c].astype(str).str.replace("$", "", regex=False).astype(float)
    o, h, lo, c = money("open"), money("high"), money("low"), money("close")
    y = (df["percent_change_next_weeks_price"] > 0).astype(int).to_numpy()
    X = pd.DataFrame({
        "stock": df["stock"].astype(str), "quarter": df["quarter"].astype(float),
        "pct_change_price": df["percent_change_price"], "pct_change_volume": df["percent_change_volume_over_last_wk"],
        "log_volume": np.log(df["volume"].astype(float)), "range": (h - lo) / c, "body": (c - o) / o,
        "days_to_dividend": df["days_to_next_dividend"], "dividend_return": df["percent_return_next_dividend"],
    })
    return _frame_to_numeric(X), y


# ------------------------------------------------------------------ large real-world data (v3)
# Added to answer "too many small or synthetic datasets": five public sets with 50k-540k rows from
# particle physics, hospital records, aviation, retail and GPU engineering, each capped at 100k rows.


def _miniboone():
    """Roe et al. (2005): MiniBooNE particle identification, electron neutrinos (signal) vs muon neutrinos.

    468 events carry the sentinel -999 in every variable (failed reconstruction); they are dropped on
    their inputs alone.
    """
    d = _openml(41150)
    df = d.data.astype(float)
    keep = ~(df <= -998).any(axis=1)
    return df[keep].to_numpy(dtype=np.float32), (d.target[keep].astype(str) == "True").astype(int).to_numpy()


def _icd9_group(code: pd.Series) -> pd.Series:
    """ICD-9 diagnosis code -> the nine groups of Strack et al. (2014), Table 2."""
    s = code.astype(str)
    num = pd.to_numeric(s.where(~s.str[0].isin(["V", "E"])), errors="coerce")
    out = pd.Series("other", index=s.index)
    out[(num >= 390) & (num <= 459) | (num == 785)] = "circulatory"
    out[(num >= 460) & (num <= 519) | (num == 786)] = "respiratory"
    out[(num >= 520) & (num <= 579) | (num == 787)] = "digestive"
    out[np.floor(num) == 250] = "diabetes"
    out[(num >= 800) & (num <= 999)] = "injury"
    out[(num >= 710) & (num <= 739)] = "musculoskeletal"
    out[(num >= 580) & (num <= 629) | (num == 788)] = "genitourinary"
    out[(num >= 140) & (num <= 239)] = "neoplasms"
    out[s.isin(["?", "nan"])] = "missing"
    return out


def _diabetes130():
    """Strack et al. (2014): 130 US hospitals, 1999-2008; is a diabetic patient readmitted within 30 days?

    Following the original study: one encounter per patient (the first, so no patient is in both train
    and test), encounters ending in death or hospice are dropped (no readmission is possible), and
    diagnosis codes are grouped into nine ICD-9 chapters. Identifiers and weight (97% missing) are dropped.
    """
    d = _openml(4541)
    df = d.data.copy()
    df["y"] = (d.target.astype(str) == "<30").astype(int)
    df = df.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")
    df = df[~df["discharge_disposition_id"].astype(int).isin([11, 13, 14, 19, 20, 21])]
    y = df.pop("y").to_numpy()
    df = df.drop(columns=["encounter_id", "patient_nbr", "weight"])
    for c in ("diag_1", "diag_2", "diag_3"):
        df[c] = _icd9_group(df[c])
    for c in ("admission_type_id", "discharge_disposition_id", "admission_source_id"):
        df[c] = df[c].astype(str)
    df["age"] = df["age"].astype(str).str.extract(r"\[(\d+)-")[0].astype(float)  # ordinal decade
    return _frame_to_numeric(df.reset_index(drop=True)), y


def _airlines():
    """US domestic flights (ASA Data Expo 2009, via Ikonomovska): will the flight arrive late?

    Inputs: airline, flight number, origin and destination airports, day of week, departure time and
    scheduled duration, all known before departure.
    """
    d = _openml(1169)
    df = d.data.copy()
    df["DayOfWeek"] = df["DayOfWeek"].astype(str)
    return _frame_to_numeric(df), _encode_labels(d.target)


def _black_friday():
    """Black Friday retail transactions (Analytics Vidhya): purchase amount from customer and product category."""
    d = _openml(41540)
    df = d.data.copy()
    for c in ("Occupation", "Marital_Status", "Product_Category_1", "Product_Category_2", "Product_Category_3"):
        df[c] = df[c].astype(str)
    return _frame_to_numeric(df), d.target.to_numpy(dtype=float)


def _sgemm():
    """Nugteren & Codreanu (2015): runtime of a GPU matrix-multiply kernel under 14 tuning parameters.

    Target: log of the first of four timed runs (run times span two orders of magnitude).
    """
    d = _openml(44961)
    return _frame_to_numeric(d.data), np.log(d.target.to_numpy(dtype=float))


@dataclass
class Spec:
    loader: Callable
    task: str
    difficulty: str
    source: str
    citation: str
    max_n: int | None = None
    metric: str = ""  # "" = accuracy (classification) / R^2 (regression); "auc" for imbalanced binary sets
    domain: str = "science"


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
    # ---------------- business: marketing, insurance, corporate finance, audit, credit, equities
    "bank_marketing": Spec(_bank_marketing, "classification", "hard", "OpenML 1461", "moro2014data",
                           metric="auc", domain="business"),
    "fremtpl": Spec(_fremtpl, "classification", "hard", "OpenML 41214", "noll2018case", 50_000,
                    metric="auc", domain="business"),
    "polish_bankruptcy": Spec(_polish_bankruptcy, "classification", "hard", "UCI 365", "zieba2016ensemble",
                              metric="auc", domain="business"),
    "taiwan_bankruptcy": Spec(_taiwan_bankruptcy, "classification", "hard", "UCI 572", "liang2016financial",
                              metric="auc", domain="business"),
    "credit_default": Spec(_credit_default, "classification", "hard", "OpenML 42477", "yeh2009comparisons",
                           metric="auc", domain="business"),
    "audit_risk": Spec(_audit_risk, "classification", "hard", "UCI 475", "hooda2018fraudulent", domain="business"),
    "dow_jones": Spec(_dow_jones, "classification", "hard", "UCI 312", "brown2013dynamic", domain="business"),
    "cas_reserving": Spec(_cas_reserving, "regression", "hard", "CAS Schedule P", "meyers2011loss",
                          domain="business"),
    # ---------------- large real-world data (v3): 50k-540k rows upstream, capped at 100k
    "miniboone": Spec(_miniboone, "classification", "hard", "OpenML 41150", "roe2005boosted", LARGE_N),
    "diabetes130": Spec(_diabetes130, "classification", "hard", "OpenML 4541", "strack2014impact", LARGE_N,
                        metric="auc"),
    "airlines": Spec(_airlines, "classification", "hard", "OpenML 1169", "ikonomovska2011learning", LARGE_N,
                     domain="business"),
    "black_friday": Spec(_black_friday, "regression", "hard", "OpenML 41540", "blackfriday2019", LARGE_N,
                         domain="business"),
    "sgemm": Spec(_sgemm, "regression", "hard", "OpenML 44961", "nugteren2015cltune", LARGE_N),
}
LARGE = [k for k, v in REGISTRY.items() if v.max_n == LARGE_N]


def metric_of(spec_or_name) -> str:
    spec = REGISTRY[spec_or_name] if isinstance(spec_or_name, str) else spec_or_name
    return spec.metric or ("accuracy" if spec.task == "classification" else "r2")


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
        # drop constant columns (NaNs are imputed per split later, so ignore them here)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns
            keep = np.nanstd(X, axis=0) > 0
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
        metric=metric_of(spec),
        domain=spec.domain,
    )


def split_dataset(ds: Dataset, seed: int, test_size: float = 0.2) -> Split:
    """Deterministic stratified split + train-only median imputation and standardization."""
    strat = ds.y if ds.task == "classification" else None
    Xtr, Xte, ytr, yte = train_test_split(
        ds.X, ds.y, test_size=test_size, random_state=seed, stratify=strat
    )
    if np.isnan(Xtr).any() or np.isnan(Xte).any():
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns
            med = np.nan_to_num(np.nanmedian(Xtr, axis=0))
        Xtr, Xte = np.where(np.isnan(Xtr), med, Xtr), np.where(np.isnan(Xte), med, Xte)
    sc = StandardScaler().fit(Xtr)
    Xtr = sc.transform(Xtr).astype(np.float32)
    Xte = np.clip(sc.transform(Xte), -20, 20).astype(np.float32)
    if ds.task == "regression":
        m, s = float(ytr.mean()), float(ytr.std() or 1.0)
        return Split(Xtr, Xte, (ytr - m) / s, (yte - m) / s, ds.task, m, s, ds.metric)
    return Split(Xtr, Xte, ytr, yte, ds.task, metric=ds.metric)
