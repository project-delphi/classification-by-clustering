# AGENTS.md

Guidance for AI coding agents (Claude Code, Codex, Cursor, …) and humans working
in this repository. Read this first.

## What this repo is

Research code, paper and microsite for **"Partitions All the Way Down:
Classification and Regression by Stacked Clustering"**. A bank of heterogeneous
clusterings (k-means, bisecting k-means, random-projection k-means, GMM, Ward,
BIRCH, spectral, HDBSCAN) is fit **without labels**. Every point is encoded as the
cells it falls in (sparse one-hot plus soft codes), and an L1 or L2 linear model
maps the codes to the target. We benchmark this on 17 datasets against linear, RFF,
kNN, random forest and gradient boosting baselines.

## Layout

```
src/cbc/
  data.py          dataset registry (17 sets), loading, caching, fingerprints, splits
  encoders.py      one class per clustering family -> list[Block] of codes
  stack.py         ClusterStackFeaturizer + DEFAULT_BANK (the method)
  heads.py         L1/L2/EN linear read-outs, shared model-selection protocol
  methods.py       every method in the paper behind run_method(name, split, seed, cache)
  metrics.py       accuracy / R^2 (primary), log-loss, F1, RMSE, MAE
  stats.py         Friedman, Nemenyi CD, Holm-corrected Wilcoxon
  experiments/     toy, benchmark, ablation, scaling, label_efficiency, sparsity
  runner.py        parallel, resumable executor: one JSON per task in results/raw/
  report.py        results -> figures (paper/figures, site/assets/img), LaTeX tables,
                   _variables.yml (paper numbers), site/data/*.json
  style.py         figure palette (CVD-validated) and matplotlib style
  cli.py           `cbc data|run|report|verify`
configs/           full.yaml (paper), smoke.yaml (CI), reference manifests
_quarto.yml        Quarto website: index.qmd (microsite) + paper/index.qmd (paper, HTML + PDF)
_variables.yml     GENERATED: every number in the paper, used as {{< var Name >}}
paper/             index.qmd, sections/*.qmd, refs.bib, _preamble.tex; figures/ tables/ are GENERATED
site/              microsite assets (three.js r170 vendored, CSS); data/ and assets/img/ are GENERATED
prompts/           reproduce.md: the headless reproduction prompt
scripts/           reproduce_with_claude.sh: runs prompts/reproduce.md with `claude -p`
tests/             pytest suite (fast, < 10 s)
```

## Commands

| Goal | Command | Time (10-core laptop) |
|---|---|---|
| Install pinned env | `make env` | 1 min |
| Unit tests | `make test` | 10 s |
| End-to-end smoke | `make smoke` | ~3 min |
| Download data | `make data` | 2–5 min (first time) |
| All experiments | `make experiments` | ~4 h, resumable |
| Figures/tables/site data | `make report` | 1 min |
| Site + paper (HTML, PDF) | `make paper` | 1 min (first run may install LaTeX packages) |
| Live preview | `make serve` | |
| Publish to GitHub Pages | `make publish` | 1 min |
| Verify vs reference | `make verify` | instant |
| Everything | `make all` | |
| Headless reproduction by Claude | `./scripts/reproduce_with_claude.sh` | |

Run a single experiment or dataset with
`uv run cbc run -e benchmark --dataset letter`. Add `--force` to recompute existing tasks.

## Invariants (do not break)

1. **Numbers come from code, never from hand.** The paper reads every number from
   `_variables.yml` (`{{< var Name >}}`) and `paper/tables/*`, which `cbc report` writes. If you
   change a claim in `paper/sections/*.tex`, it must be backed by a macro or table
   that report generates. Do not hard-code a result.
2. **The test split is sacred.** Clusterers, scalers and hyper-parameter selection
   only ever see training data (`heads.select_and_fit` makes an inner validation
   split). In `label_efficiency`, clusterers may see *all training inputs* (labels
   hidden). That is the point of the experiment, and it is still test-clean.
3. **Same protocol for every method.** A new baseline goes into `methods.py` and uses
   `select_and_fit` with a fixed grid. Its grid size should be comparable to the others.
4. **Seeds.** Everything is seeded from the task seed. `PYTHONHASHSEED=0` is set by
   the Makefile. BLAS/OpenMP thread counts can perturb k-means/lbfgs in the 3rd decimal;
   `cbc verify` uses tolerance 0.015 for that reason.
5. **Resumability.** The runner skips tasks whose JSON exists. If you change a
   method's code, delete the affected `results/raw/<experiment>/` files (or run with
   `--force`), or the change will silently not take effect.
6. **Generated files.** Do not hand-edit `paper/figures`, `paper/tables`,
   `_variables.yml`, `site/data`, `site/assets/img`. Edit `report.py` instead.
7. **Data fingerprints.** `configs/data_manifest.reference.json` holds SHA-256
   prefixes of the processed arrays. If `cbc data` reports a mismatch, upstream data
   changed. Report it, don't "fix" it.

## Adding things

- **A clustering family:** subclass `Encoder` in `encoders.py` (`fit(X, rng)`,
  `transform(X) -> list[Block]`), register it in `FAMILIES`, add it to `DEFAULT_BANK`
  (`stack.py`), to `style.FAMILY_GROUP`, and to the ablation `FAMS` list. Add a test
  in `tests/test_core.py`.
- **A dataset:** a loader plus a `Spec` in `data.REGISTRY` (with a BibTeX key that
  exists in `paper/refs.bib`), then add it to `configs/full.yaml`. Run `make data`
  and commit the updated manifest.
- **A figure:** a `fig_*` function in `report.py` that saves through `save()`, so it
  lands in both `paper/figures/*.pdf` and `site/assets/img/*.png`.

## Style

Python 3.12, `ruff` (line length 120), type hints where helpful, docstrings that
say *why*. Keep experiment code free of plotting and plotting code free of fitting.
Figures follow `style.py` (role-based colour: SCF = blue, RFF = orange, GBDT =
aqua, linear = grey). The site follows the palette defined at the top of
`site/assets/css/site.css`.

## Gotchas

- `fetch_openml` ARFF parsing breaks with pandas 3, so pandas is pinned `<3`. Two
  datasets (superconduct, year) are read from OpenML's parquet mirror because their
  ARFF files 404.
- `LogisticRegression(penalty=...)` is deprecated in scikit-learn 1.9, so use
  `l1_ratio`. L1 logistic uses LIBLINEAR one-vs-rest (`heads.SparseLogistic`),
  which is about 30× faster than saga on sparse codes.
- Spectral clustering may warn "graph is not fully connected" on small or odd
  data. That is harmless.
- `make paper` needs Quarto with TinyTeX (`quarto install tinytex`) and network access on its
  first run.
- The microsite uses ES modules. Open it through `make serve`, not `file://`.
- Paper PDF: two-column `article` with pdflatex + newtx. Markdown tables become
  `longtable`, which fails in two-column mode, so `report.py` writes every table twice:
  `*.tex` (raw tabular, PDF) and `*.md` (pipe table, HTML), chosen with
  `content-visible when-format`. Include paths are relative to `paper/index.qmd`.
- `index.qmd` is `minimal: true` so the microsite keeps its own CSS and nav; the Quarto
  theme is set only in `paper/index.qmd`.
- In `.qmd`, don't put a digit right after a closing `$` and don't use `~`
  (pandoc subscript).
