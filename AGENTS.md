# AGENTS.md

Guidance for AI coding agents (Claude Code, Codex, Cursor, …) and for people working in this repository. This file
covers what applies everywhere. The rules for each area are in `.claude/rules/` (listed at the end). Claude Code
loads each rule file when it works on matching files. Other agents should read the matching file before editing that
area.

## What this repo is

This repo holds the research code, paper and microsite for **"Clustering Features Without Clustering: Classification
and Regression by Stacked Clustering and Random Landmarks"**. It was formerly called "Partitions All the Way Down",
and the journal version is titled "Do Clustering Features Need Clustering?".

The method fits a bank of clusterings **without labels**: k-means, bisecting k-means, random-projection k-means, GMM,
Ward, BIRCH, spectral and HDBSCAN. Each point is encoded by the cells it falls in, using sparse one-hot codes plus
graded triangle and mixture codes. An L1 or L2 linear model then maps the codes to the target.

The paper names the variants by their codes:

- **SCF** is the full bank (`scf_*` in the code).
- **LTC** uses only the k-means triangle code (`kmtri_*`).
- **RTC** uses triangle codes around *random* training points, with no clustering at all (`rsc_*`).

The review round (v6) asks whether clustering is needed at all, which comes down to comparing RTC with LTC. The
benchmark covers 30 datasets: 20 scientific and 10 from business and finance. Five of them are large real-world sets
of up to 100,000 rows. The baselines are linear models, kernel methods, kNN, an MLP, tree ensembles and tabular
foundation models. The method ships as scikit-learn estimators.

## Layout

```
src/cbc/
  estimators.py   StackedClusterClassifier / StackedClusterRegressor: the public library API
  encoders.py     one Encoder per clustering family -> list[Block] of codes, registered in FAMILIES
  stack.py        ClusterStackFeaturizer and the banks: DEFAULT_BANK (the method), EXTENDED_BANK, RANDOM_TRIANGLE_BANK (RTC)
  combine.py      Consensus (k-means on the hard code), Crossed (pairwise cell intersections)
  heads.py        L1/L2/elastic-net/group-lasso read-outs; select_and_fit, the shared model-selection protocol
  methods.py      every method in the paper behind run_method(name, split, seed, cache)
  data.py         the 30-dataset registry (task, domain, primary metric), loading, caching, fingerprints, splits
  experiments/    one module per experiment: tasks(cfg) -> work items, run(task, cfg) -> rows; registry in __init__.py
  runner.py       parallel, resumable executor: one JSON per task in results/raw/<experiment>/
  report.py       results -> figures, tables, _variables.yml (every number in the paper), site/data/*.json
  report_v6.py    review-round evidence: wide-grid rows, the confirmatory family, intervals, calibration
  metrics.py stats.py style.py cli.py (`cbc data|run|report|verify`)
configs/          full.yaml (paper), smoke.yaml (CI), run_v*.yaml (partial runs: `extends: full.yaml`), reference manifests
paper/            research paper: index.qmd + sections/*.qmd, refs.bib; figures/ and tables/ are generated
submission/       separate Quarto project: anonymous TMLR / NeurIPS versions and the public journal PDF
companion/        student guide (HTML + PDF)      api/  API reference
index.qmd         front page of the website      tour/  interactive explainers      evidence/  every result, with filters
site/             what those three pages share: partials/ (menu, footer), assets/js, assets/css; data/ is generated
reviews/          referee reports, response, analysis_plan.md (the pre-registered v6 analysis)
prompts/ scripts/ headless reproduction (reproduce.md, reproduce_with_claude.sh), make_supplement.py, fetch_tabpfn_weights.py
.claude/agents/   reviewer personas for student-facing text: undergrad-reviewer, pedagogy-reviewer
```

## Commands

| Goal | Command | Time (10-core laptop) |
|---|---|---|
| Install pinned env | `make env` (`uv sync --frozen`) | 1 min |
| Unit tests | `make test` | 10 s |
| One test | `uv run pytest tests/test_core.py -k <name> -q` | |
| Lint | `make lint` (`ruff check src tests`) | |
| End-to-end smoke (writes `results_smoke/`) | `make smoke` | ~3 min |
| Download data | `make data` | 2–5 min (first time) |
| All experiments | `make experiments` | ~10 h, resumable |
| One experiment, one dataset | `uv run cbc run -e benchmark --dataset letter` (add `--force` to recompute) | |
| A partial run | `uv run cbc run --config configs/run_v6_wide.yaml` | |
| Figures, tables, `_variables.yml`, site data | `make report` | 1 min |
| Site + paper (HTML, PDF) + journal PDF | `make paper` | 1 min (first run may install LaTeX packages) |
| Live preview at localhost:8000 | `make serve` | |
| Publish to GitHub Pages | `make publish` | 1 min |
| Release to PyPI | see *Releasing* below | |
| Check results against the reference | `make verify` | instant |
| Everything | `make all` | |

The Makefile exports `PYTHONHASHSEED=0`. Export it yourself when you call `uv run cbc …` directly.

## Invariants (do not break)

1. **Numbers come from code, never from hand.** Every number in the paper, the guide and the submission comes from
   `_variables.yml` (`{{< var Name >}}`) or from `paper/tables/*`, and `cbc report` writes both. If a changed claim
   needs a new number, add it in `report.py`. Never hard-code a result.
2. **The test split is sacred.** Clusterers, scalers and hyper-parameter selection see only training data
   (`heads.select_and_fit` makes an inner validation split). One exception is `label_efficiency`, where clusterers
   may see *all training inputs* with the labels hidden. That is the point of the experiment, and it is still
   test-clean.
3. **Same protocol for every method.** Every method uses `select_and_fit` with a fixed grid of comparable size. It
   selects and scores on the dataset's primary metric (`data.metric_of`, passed as `metric=split.metric`).
4. **Seeds.** Everything is seeded from the task seed. BLAS and OpenMP thread counts can move k-means and lbfgs
   results in the 3rd decimal, which is why `cbc verify` uses a tolerance of 0.015.
5. **Resumability.** The runner skips any task whose JSON already exists. If you change a method's code, delete the
   affected `results/raw/<experiment>/` files or run with `--force`. Otherwise the change silently has no effect.
6. **Generated files.** Don't hand-edit `paper/figures`, `paper/tables`, `_variables.yml`, `site/data` or
   `site/assets/img`. Edit `report.py` and run `make report` instead.
7. **Data fingerprints.** `configs/data_manifest.reference.json` holds SHA-256 prefixes of the processed arrays. A
   mismatch from `cbc data` means the upstream data changed. Report it; don't "fix" it.
8. **The v6 analysis is pre-registered.** `reviews/analysis_plan.md` fixes these before the results are seen:
   - the confirmatory family and decision rule (`report.PLANNED_PAIRS`, `report_v6.LM_HO_PAIRS`)
   - the ROPE (`report_v6.ROPE`) and the equivalence thresholds
   - the split into 8 exploration and 22 held-out datasets
   - each dataset's metric, and the seeds

   Don't change any of them. Label any later analysis *post hoc*, run it on the exploration sets, and keep it out
   of the planned comparisons.

## Releasing

The PyPI name is `classification-by-clustering`; the import name and the command are `cbc`. To release:

1. Raise the version in `pyproject.toml` **and** `src/cbc/__init__.py`, run `uv lock`, and merge to `main`.
2. Publish a GitHub release tagged `v<version>`: `gh release create v0.3.0 --generate-notes`.

`.github/workflows/publish.yml` then builds and uploads it. It holds no password: PyPI trusts that workflow file and
its `pypi` environment by name, so renaming either one breaks releases until PyPI is told. A version can never be
uploaded twice, even after deleting it, so fix a bad release with a new version. The site's text goes live separately,
with `make publish`.

## Running long jobs

- **Keep the Mac awake.** A run of an hour or more stops when the laptop sleeps. Run it under `caffeinate -ims`, or
  attach `caffeinate -ims -w <pid>` to a job that is already running. With the lid closed, the Mac still sleeps
  unless it is on power with an external display.
- **Detach the job from the agent's session.** A job started from the agent's shell can be killed when the session
  ends or its context is compacted, even with `&` or `nohup`. Use `screen` instead, for example
  `screen -dmS cbc caffeinate -ims uv run cbc run --config configs/full.yaml`.
- **Don't run the modern parts alongside CPU parts on a 16 GB laptop.** The modern parts are `modern`, `tabpfn`
  and `tabicl`, and running them with CPU parts thrashes swap. Run them one after the other.

## Style

- Python 3.12 and `ruff` (line length 120). Add type hints where they help, and write docstrings that say *why*.
- Keep experiment code free of plotting, and plotting code free of fitting.
- Figures follow `style.py`, which assigns colour by role: SCF blue, RFF orange, GBDT aqua, linear grey.

## Topic rules (`.claude/rules/`)

| File | Read before touching | Covers |
|---|---|---|
| `library.md` | `encoders.py`, `stack.py`, `combine.py`, `heads.py`, `estimators.py`, `api/` | adding a clustering family, raw-space encoders, estimator API and docs sync, core-only dependencies |
| `experiments.md` | `experiments/`, `methods.py`, `runner.py`, `data.py`, `configs/`, `results/` | benchmark parts and the wide protocol, adding a baseline or dataset, large sets, modern baselines and their weights |
| `report.md` | `report.py`, `report_v6.py`, `style.py`, `stats.py`, generated outputs | adding a figure or number, tables for PDF and HTML, wide-row replacement, incomplete seeds |
| `writing.md` | `paper/`, `submission/`, `companion/`, `_quarto.yml` | page limits, keeping the submission text in sync, NeurIPS status, Quarto and LaTeX gotchas |
| `site.md` | `index.qmd`, `tour/`, `evidence/`, `site/`, `companion/` | undergraduate audience and reviewer agents, one menu on every page, data-driven text, laptop-only layout, Quarto settings that must stay |
