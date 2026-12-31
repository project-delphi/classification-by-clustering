"""Optional, post hoc HIGGS cost demo for the website. Never run by the paper pipeline.

From the repository root, run .venv/bin/python scripts/profile_site_costs.py to replace the
site snapshot on a different machine. Each fit gets its own process so a previous peak cannot
be charged to the next method. Only the training input is loaded when we read peak RSS.
"""

from __future__ import annotations

import itertools
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.kernel_approximation import Nystroem, RBFSampler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from cbc import ClusterStackFeaturizer
from cbc.heads import default_grid, linear_head, select_and_fit

SEEDS = [0, 1, 2]
ROWS = [2500, 10000, 40000]
WIDTHS = [64, 256, 512]
METHODS = ["rtc", "nystrom", "rff", "anchor"]
NEIGHBOURS = 5
GRID = default_grid("classification", "l2")


def fit_map(method, X, m, seed):
    """Expose the cost of d by keeping all columns. Use the same feature count in each arm."""
    if method == "rtc":
        bank = {"random-voronoi": {"ks": [m], "n_draws": 1, "encoding": "triangle"}}
        rtc = ClusterStackFeaturizer(bank, pca_dim=None, random_state=seed).fit(X)
        return lambda rows: rtc.transform(rows).toarray()
    if method == "anchor":
        anchors = X[np.random.default_rng(seed).choice(len(X), m, replace=False)]
        search = NearestNeighbors(n_neighbors=NEIGHBOURS, algorithm="brute").fit(anchors)
        return lambda rows: search.kneighbors_graph(rows, mode="connectivity").astype(np.float32)
    kernel = {"nystrom": Nystroem, "rff": RBFSampler}[method]
    return kernel(gamma=1 / X.shape[1], n_components=m, random_state=seed).fit(X).transform


def measure(folder, method, m, seed):
    X, y = np.load(folder / "train.npy"), np.load(folder / "labels.npy")
    start = time.perf_counter()
    scaler = StandardScaler(copy=False)
    X = scaler.fit_transform(X)
    transform = fit_map(method, X, m, seed)
    features = transform(X)
    fit = select_and_fit(lambda c: linear_head("classification", "l2", c, seed, wide=True), GRID,
                         features, y, "classification", seed, metric="accuracy", tiebreak=True)
    seconds = time.perf_counter() - start
    # macOS reports bytes, Linux reports KiB. Both include the interpreter and imported libraries.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    if fit.model.path_n_capped_ or fit.model.n_iter_.max() >= fit.model.max_iter:
        raise RuntimeError("A fit hit the iteration cap")
    test = scaler.transform(np.load(folder / "test.npy"))
    correct = int(np.sum(fit.model.predict(transform(test)) == np.load(folder / "answers.npy")))
    return [len(X), X.shape[1], m, method, seed, correct, round(seconds, 6), peak]


def profile(folder):
    from cbc.data import load

    ds = load("higgs")
    fingerprint = ds.fingerprint()
    if fingerprint != json.loads(Path("configs/data_manifest.reference.json").read_text())["higgs"]["fingerprint"]:
        raise ValueError(f"HIGGS data changed ({fingerprint})")
    original = ds.X.shape[1]
    dimensions = [original, 128, 512]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", PYTHONHASHSEED="0")
    records = []
    for seed in SEEDS:
        train, test = train_test_split(np.arange(len(ds.y)), test_size=0.2, random_state=seed, stratify=ds.y)
        rng = np.random.default_rng(seed + 1000)
        noise = rng.standard_normal((len(ds.y), max(dimensions) - original), dtype=np.float32)
        X = np.column_stack([ds.X, noise])
        np.save(folder / "answers.npy", ds.y[test])
        for n, d in itertools.product(ROWS, dimensions):
            # Nested prefixes hold the split, real inputs and previously added noise columns fixed.
            np.save(folder / "train.npy", X[train[:n], :d])
            np.save(folder / "labels.npy", ds.y[train[:n]])
            np.save(folder / "test.npy", X[test, :d])
            jobs = list(itertools.product(WIDTHS, METHODS))
            rng.shuffle(jobs)
            for m, method in jobs:
                cmd = [sys.executable, __file__, str(folder), method, str(m), str(seed)]
                records.append(json.loads(subprocess.check_output(cmd, env=env)))
            print(f"Seed {seed}, n={n}, d={d} complete", flush=True)
    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    meta = {"dataset": ds.name, "fingerprint": fingerprint, "original_d": original, "n_test": len(test),
            "cpu": cpu, "system": platform.system(), "sklearn": sklearn.__version__, "seeds": SEEDS,
            "neighbours": NEIGHBOURS, "grid": GRID,
            "columns": ["n", "d", "m", "method", "seed", "correct", "seconds", "peak_bytes"]}
    # One observation per line keeps the raw measurements easy to inspect.
    header = json.dumps(meta, indent=2).removesuffix("\n}")
    lines = ",\n".join("    " + json.dumps(row) for row in sorted(records))
    Path("site/cost-profile.json").write_text(header + ',\n  "rows": [\n' + lines + "\n  ]\n}\n")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        with tempfile.TemporaryDirectory() as directory:
            profile(Path(directory))
    else:
        print(json.dumps(measure(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))))
