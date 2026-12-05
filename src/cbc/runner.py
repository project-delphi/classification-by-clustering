"""Resumable, parallel experiment runner.

One JSON file per task in ``<results_dir>/raw/<experiment>/<task-key>.json``;
existing files are skipped, so ``cbc run`` is idempotent and resumable.
Workers are processes (loky); BLAS/OpenMP threads are capped per worker so the
total thread count is ``n_workers * threads_per_worker``.
"""

from __future__ import annotations

import json
import platform
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from .experiments import EXPERIMENTS


def task_key(task: dict) -> str:
    return "__".join(f"{k}={v}" for k, v in sorted(task.items()))


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def _run_one(exp_name, task, cfg, path: Path):
    warnings.filterwarnings("ignore")
    t = time.perf_counter()
    with threadpool_limits(cfg.get("threads_per_worker", 2)):
        try:
            rows = EXPERIMENTS[exp_name].run(task, cfg)
            status = "ok"
            err = None
        except Exception:  # noqa: BLE001 - record and continue, reported at the end
            rows, status, err = [], "error", traceback.format_exc()
    payload = {"experiment": exp_name, "task": task, "status": status, "error": err,
               "seconds": time.perf_counter() - t, "rows": rows,
               "host": {"python": platform.python_version(), "machine": platform.machine()}}
    if status == "ok":
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(_jsonable(payload)))
        tmp.replace(path)
    return exp_name, task, status, payload["seconds"], err


def run_experiments(cfg: dict, names: list[str], force: bool = False, only_dataset: str | None = None):
    root = Path(cfg.get("results_dir", "results")) / "raw"
    jobs = []
    for name in names:
        for task in EXPERIMENTS[name].tasks(cfg):
            if only_dataset and task.get("dataset", task.get("toy")) != only_dataset:
                continue
            p = root / name / f"{task_key(task)}.json"
            if p.exists() and not force:
                continue
            jobs.append((name, task, p))
    # big datasets first => better load balancing
    from .data import REGISTRY

    def weight(j):
        d = j[1].get("dataset")
        return -(REGISTRY[d].max_n or 0) if d else 0

    jobs.sort(key=weight)
    print(f"[cbc] {len(jobs)} task(s) to run with {cfg.get('n_workers', 4)} workers", flush=True)
    if not jobs:
        return []
    results = Parallel(n_jobs=cfg.get("n_workers", 4), verbose=0, return_as="generator_unordered")(
        delayed(_run_one)(n, t, cfg, p) for n, t, p in jobs
    )
    failures = []
    for i, (n, t, status, secs, err) in enumerate(results, 1):
        print(f"[cbc] {i:4d}/{len(jobs)} {status:5s} {secs:7.1f}s {n} {t}", flush=True)
        if status != "ok":
            failures.append((n, t, err))
            print(err, flush=True)
    return failures
