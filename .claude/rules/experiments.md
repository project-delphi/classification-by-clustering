---
paths:
  - "src/cbc/experiments/**"
  - "src/cbc/methods.py"
  - "src/cbc/runner.py"
  - "src/cbc/data.py"
  - "src/cbc/cli.py"
  - "configs/**"
  - "results/**"
---

# Experiments, baselines, data and runs

## Methods and the benchmark

- **Each experiment module** exposes `tasks(cfg)` and `run(task, cfg)` and is registered in
  `experiments.EXPERIMENTS`. Its config block lives in `configs/full.yaml`.
- **Code names differ from paper names.** `methods.PRETTY` and `report_v6.SHORT` map them: `rsc_l2` is RTC,
  `kmtri_l2` is LTC, and `scf_l2` is SCF.
- **Benchmark parts.** Each (dataset, seed) runs as one task per part, so adding methods never invalidates earlier
  results. The parts are listed in `experiments/benchmark.PARTS`:
  - `main` and `extra` (RBF SVM, SCF + linear SVM, MLP)
  - the v4 parts: `rsc` (RTC, RTC-local, Nyström), `modern` (CatBoost, RealMLP, TabM), `tabpfn` and `controls`
  - the v6 parts: `tabicl`, and `wide_rtc`, `wide_ltc` and `wide_scf`

  A config picks parts with `benchmark.parts`. The default is `[main, extra]`.
- **The wide protocol.** The `wide_*` parts rerun every L2 read-out and kernel baseline with nine-value penalty paths
  and median-heuristic bandwidths. Their rows carry `grid: wide` and replace the v5 rows they rerun (see `report.md`).
- **Adding a baseline.**
  1. Put it in `EXTRA_METHODS` or a new part, not in the main list, so existing results stay valid.
  2. Use `heads.select_and_fit` with a fixed grid about the same size as the others' grids, and pass
     `metric=split.metric`.
  3. Give it a `PRETTY` name, a colour and marker in `style`, and a `report.KIND`.
- **Partial-run configs.** `configs/run_v*.yaml` files start with `extends: full.yaml`. `cli.load_config` merges them
  one level deep. Each sets `experiments`, its parts, `n_workers` and `threads_per_worker`.

## Data

- **Adding a dataset.**
  1. Write a loader and add a `Spec` to `data.REGISTRY`. Its BibTeX key must exist in `paper/refs.bib`.
  2. Add the dataset to `configs/full.yaml`.
  3. Run `make data` and commit the updated manifest.
- **Primary metric.** Imbalanced binary business sets use ROC-AUC. All others use accuracy or R². `data.metric_of`
  gives the metric for each dataset.
- **Large sets.** The five sets in `data.LARGE` are capped at `data.LARGE_N` rows, and each task takes minutes.
  `diabetes130` drops repeat encounters and hospice or death discharges before it labels.
- **Loading quirks.** `fetch_openml` ARFF parsing breaks with pandas 3, so pandas is pinned below 3. `superconduct`
  and `year` come from OpenML's parquet mirror because their ARFF files return 404.

## Modern baselines

- **Install.** `modern`, `tabpfn`, `tabicl` and the CatBoost arm of `multitask` need `uv sync --group modern`.
- **Device.** Neural models use `CBC_TORCH_DEVICE` if it is set, else CUDA, then MPS, then CPU.
- **TabICL.**
  - It replaces an auto-detected MPS with the CPU, because its context swaps on a 16 GB Mac's GPU.
  - It skips sets wider than `methods.TABICL_MAX_FEATURES` (200). The skip is saved like a result, so raising the
    limit needs `--force`.
- **Weights.**
  - The `tabpfn` part runs TabPFN **v2**, whose weights download without a licence gate and are cached in
    `~/Library/Caches/tabpfn`.
  - TabICL's weights come from Hugging Face.
  - Only TabPFN v2.5 and later are gated. For those, the user accepts the licence at Prior Labs and runs
    `scripts/fetch_tabpfn_weights.py` with their own `TABPFN_TOKEN`. Agents must not handle that token.
