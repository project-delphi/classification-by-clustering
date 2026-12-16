# AGENTS.md

Guidance for AI coding agents (Claude Code, Codex, Cursor, …) and humans working
in this repository. Read this first.

## What this repo is

Research code, paper and microsite for **"Clustering Features Without Clustering:
Classification and Regression by Stacked Clustering and Random Landmarks"** (formerly "Partitions All the Way
Down"; the journal version is titled "Do Clustering Features Need Clustering?"). A bank of heterogeneous
clusterings (k-means, bisecting k-means, random-projection k-means, GMM, Ward,
BIRCH, spectral, HDBSCAN; optionally per-feature bins and feature-triple k-means) is fit **without labels**. Every point is encoded as the
cells it falls in (sparse one-hot plus graded triangle and mixture codes), and an L1 or L2 linear model
maps the codes to the target. We benchmark this on 30 datasets (20 scientific, 10
business and finance; five are large real-world sets of up to 100,000 rows) against linear, RFF, RBF-SVM, kNN, MLP, random forest and
gradient boosting baselines, and ship the method as scikit-learn estimators.

## Layout

```
src/cbc/
  estimators.py    StackedClusterClassifier / StackedClusterRegressor (public library API)
  data.py          dataset registry (30 sets, each with a task, domain and primary metric),
                   loading, caching, fingerprints, splits
  encoders.py      one class per clustering family -> list[Block] of codes; random-voronoi
                   and random-trees are controls, registered but not in DEFAULT_BANK
  stack.py         ClusterStackFeaturizer + DEFAULT_BANK (the method), EXTENDED_BANK (+ axis-aware
                   "marginal" and "subspace" families, which see raw standardised X), RANDOM_TRIANGLE_BANK
                   (RTC: triangle codes around random training points, no clustering), scale_bank
  combine.py       Consensus (k-means on the hard code), Crossed (pairwise cell intersections)
  heads.py         L1/L2/EN linear read-outs, GroupLasso (accelerated proximal gradient: group lasso over
                   code blocks, or elastic net), shared model-selection protocol; the v6 wide grids and the
                   exact ridge path (one eigendecomposition per fit split)
  methods.py       every method in the paper behind run_method(name, split, seed, cache)
  metrics.py       accuracy / R^2 (primary), log-loss, Brier, ECE, F1, RMSE, MAE
  stats.py         Friedman, Nemenyi CD, Holm-corrected Wilcoxon, sign test, Hodges-Lehmann intervals,
                   Bayesian signed-rank, DerSimonian-Laird random effects
  experiments/     toy, benchmark, ablation, scaling, label_efficiency, sparsity, combine,
                   random_partitions, granularity, extensions, balance, soft_random (why random centres
                   work: draws, k-split, diagnostics), multitask (many targets, one shared ridge),
                   illustrations (arrays for the site's 3-D scenes and the kernel-identity check),
                   noise (appended useless inputs), append (codes added to raw inputs for linear, kNN,
                   boosting), readouts (L2 / L1 / elastic net / group lasso on one code), soft_activation,
                   landmarks (centre law q^alpha x code, whitened triangle code, centre diagnostics; the 8
                   exploration sets plus a held-out check), simulation (designed study of the centre law)
  runner.py        parallel, resumable executor: one JSON per task in results/raw/
  report.py        results -> figures (paper/figures, site/assets/img), LaTeX tables,
                   _variables.yml (paper numbers), site/data/*.json
  report_v6.py     the review-round evidence: wide rows replace v5 rows, the confirmatory family on the 22
                   held-out sets, interval and Bayesian summaries, grid edges, calibration, simulation
  style.py         figure palette (CVD-validated) and matplotlib style
  cli.py           `cbc data|run|report|verify`
configs/           full.yaml (paper), smoke.yaml (CI), reference manifests
_quarto.yml        Quarto website: index.qmd (microsite), paper/index.qmd and companion/index.qmd (HTML + PDF),
                   api/index.qmd (API reference; tests/test_api_docs.py keeps its defaults in sync)
_variables.yml     GENERATED: every number in the paper, used as {{< var Name >}}
paper/             index.qmd, sections/*.qmd, refs.bib, _preamble.tex; figures/ tables/ are GENERATED
companion/         index.qmd: the student guide (HTML + PDF); reuses paper/figures and _variables.yml
submission/        anonymous venue versions: neurips.qmd (9-page limit, + checklist) and tmlr.qmd share
                   sections/*.qmd (a condensed rewrite of the paper) and reuse paper/sections/appendix.qmd;
                   its own Quarto project (links to ../_variables.yml, figures, tables, refs.bib). Render with
                   `cd submission && quarto render`. Official neurips_2026.sty / tmlr.sty are used when placed
                   in submission/, else *_layout.tex emulates the page geometry. Not part of the website.
                   journal.qmd builds the same text non-anonymously in TMLR's preprint style
                   (stacked-clustering-journal.pdf); `make paper` copies it to paper/ and the site links it as the
                   paper PDF.
site/              microsite assets: assets/js/site.js (results), explainers.js (interactive scenes),
                   common.js (shared helpers), three.js r170 vendored, CSS; data/ and assets/img/ are GENERATED
prompts/           reproduce.md: the headless reproduction prompt
scripts/           reproduce_with_claude.sh: runs prompts/reproduce.md with `claude -p`
tests/             pytest suite (fast)
.claude/agents/    reviewer personas: undergrad-reviewer (final-year student), pedagogy-reviewer
```

## Commands

| Goal | Command | Time (10-core laptop) |
|---|---|---|
| Install pinned env | `make env` | 1 min |
| Unit tests | `make test` | 10 s |
| End-to-end smoke | `make smoke` | ~3 min |
| Download data | `make data` | 2–5 min (first time) |
| All experiments | `make experiments` | ~10 h, resumable |
| Figures/tables/site data | `make report` | 1 min |
| Site + paper (HTML, PDF) + journal PDF | `make paper` | 1 min (first run may install LaTeX packages) |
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
   Selection and scoring use the dataset's primary metric (`data.metric_of`): ROC-AUC for
   the imbalanced binary business sets, accuracy or R² otherwise. Pass `metric=split.metric`.
4. **Seeds.** Everything is seeded from the task seed. `PYTHONHASHSEED=0` is set by
   the Makefile. BLAS/OpenMP thread counts can perturb k-means/lbfgs in the 3rd decimal;
   `cbc verify` uses tolerance 0.015 for that reason.
5. **Resumability.** The runner skips tasks whose JSON exists. Benchmark tasks come in parts:
   `main` (keys `{dataset, seed}`), `extra` (RBF SVM, SCF + linear SVM, MLP), and the v4 parts `rsc`
   (RTC, RTC-local, Nyström), `modern` (CatBoost, RealMLP, TabM) and `tabpfn`, so adding methods did not
   invalidate earlier results. The v6 parts `wide_rtc`, `wide_ltc` and `wide_scf` rerun every L2 read-out and kernel
   baseline under the wide protocol (`heads.py`: nine-value penalty paths, median-heuristic bandwidths); their rows
   carry `grid: wide`, and `report_v6.split_wide` lets them replace the v5 rows they rerun (the v5 rows feed the
   grid-sensitivity table). `tabicl` is a v6 part too. A config chooses parts with `benchmark.parts` (default `[main, extra]`). If you change a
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
- **A baseline method:** add it to `EXTRA_METHODS` (or a new benchmark part) rather than to the
  main list, so existing results stay valid; give it a `PRETTY` name, a `style` colour and marker,
  and a `report.KIND`.
- **Site or student-guide text:** the audience is a final-year undergraduate. Run the two
  reviewer personas in `.claude/agents/` on the change, and keep every number data-driven (site:
  from `site/data/*.json` in `site.js`; guide: `{{< var >}}`).
- **Screen sizes:** the site is for laptop and desktop screens only (about 1024px wide and up). Check
  layout at laptop widths (1024–1440px) and on a wide monitor; don't spend effort on phone layouts.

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
- **Modern baselines.** `modern`, `tabpfn`, `tabicl` and the CatBoost arm of `multitask` need
  `uv sync --group modern` (torch, pytabkit, catboost, tabpfn, tabicl). Neural models use `CBC_TORCH_DEVICE`, else
  CUDA, else MPS, else CPU; TabICL replaces an auto-detected MPS by the CPU (its context swaps on a 16 GB Mac's GPU)
  and skips sets wider than `methods.TABICL_MAX_FEATURES` (200); a skip is saved, so raising the limit needs `--force`. The `tabpfn` part runs TabPFN **v2**, whose weights download without a licence gate
  (cached in `~/Library/Caches/tabpfn`); TabICL's come from Hugging Face. Only TabPFN v2.5 and later are gated: for
  those the user accepts the licence at Prior Labs and runs `scripts/fetch_tabpfn_weights.py` with their own
  `TABPFN_TOKEN`. Agents must not handle that token.
  Running `modern` and the CPU parts at once on a 16 GB laptop thrashes swap; run them one after the other.
- **Long runs on a Mac: keep it awake.** Runs of an hour or more (`make experiments`, a benchmark part, a chain of
  `cbc run` calls) stop when the laptop sleeps. Start them under `caffeinate -ims` (e.g.
  `caffeinate -ims uv run cbc run --config configs/full.yaml`), or attach it to a running job's PID with
  `caffeinate -ims -w <pid>`. With the lid closed the Mac still sleeps unless it is on power with an external display.
  An agent should also detach the job from its own session, e.g.
  `screen -dmS cbc caffeinate -ims uv run cbc run --config configs/full.yaml`: a job started from the agent's shell
  (even with `&` or `nohup`) can be killed when the agent's session ends or its context is compacted.
- **Packaging.** Core dependencies are only numpy, scipy, scikit-learn, joblib and threadpoolctl,
  enough for `from cbc import StackedClusterClassifier`. The pipeline (data, runner, report)
  needs the `research` extra (pandas, matplotlib, pyarrow, pyyaml), which `uv sync` installs via
  the default `dev` group.
- The research paper must stay within 12 two-column pages excluding references; check with
  `pdfinfo` after `make paper`.
- The NeurIPS submission (`submission/neurips.qmd`) must keep its main text within 9 pages (references,
  appendix and checklist excluded). It is a separate condensed text: when a claim changes in `paper/sections`,
  update `submission/sections` too. **Current state:** TMLR is the target, and the NeurIPS build is about 12 pages.
  Trimming it is deferred to a later session that follows `submission/NEURIPS_PLAN.md`. Keep it compiling, but don't
  trim it during TMLR work.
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
- Encoders with `space = "raw"` (the axis-aware `marginal` and `subspace` families) receive the
  standardised raw inputs, not the PCA space. They are in `EXTENDED_BANK` only, so the paper's default
  bank and its headline numbers are unchanged; `crossed=True` skips them.
- The five large sets (`data.LARGE`) are capped at `data.LARGE_N` rows and take minutes per task;
  `diabetes130` drops repeat encounters and hospice/death discharges before labelling.
- `index.qmd` sets `html-table-processing: none`: without it Quarto tries to parse the HTML tables in
  the raw block and silently drops most of the page.
