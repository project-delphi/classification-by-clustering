# Clustering Features Without Clustering: Classification & Regression by Stacked Clustering and Random Landmarks

Fit many clustering algorithms **without labels** (k-means, bisecting k-means,
random-projection k-means, Gaussian mixtures, Ward, BIRCH, spectral, HDBSCAN), each at
several granularities. Encode every point by the cells it lands in, then let an
**L1 or L2 linear model** map those sparse codes to the target: a linear probe on an
unsupervised representation. This repository holds

- a **scikit-learn library** (`StackedClusterClassifier`, `StackedClusterRegressor`);
- a **30-dataset benchmark**, including 10 real business and finance problems (bank marketing,
  motor-insurance claims, insurance loss reserving from CAS Schedule P triangles, Polish and
  Taiwanese bankruptcy, credit default, audit risk, Dow Jones weekly direction, flight delays,
  Black Friday purchases) and five large real-world sets of up to 100,000 rows (MiniBooNE,
  diabetes readmission, airlines, Black Friday, SGEMM GPU kernels), against linear,
  random-feature, RBF-SVM, kNN, MLP, random-forest and gradient-boosting baselines;
- studies of random versus learned partitions, ways of combining partitions, ablations,
  sparsity, label efficiency, the number of cells k, raw features and axis-aware clusterings,
  and class re-weighting;
- a **research paper** (two-column PDF, at most 12 pages plus references), a **student guide**
  for final-year undergraduates, and a **website** with an interactive tour and all the results.

**Start here:** [the front page](https://project-delphi.github.io/classification-by-clustering/) says what we asked and what we found. From there:

- **Learn it:** the [student guide](https://project-delphi.github.io/classification-by-clustering/companion/)
  ([PDF](https://project-delphi.github.io/classification-by-clustering/companion/stacked-clustering-student-guide.pdf))
- **See it:** the [interactive tour](https://project-delphi.github.io/classification-by-clustering/#idea)
- **Check it:** the [evidence](https://project-delphi.github.io/classification-by-clustering/#results), the
  [short paper](https://project-delphi.github.io/classification-by-clustering/paper/stacked-clustering-journal.pdf) and the
  [full paper](https://project-delphi.github.io/classification-by-clustering/paper/)
  ([PDF](https://project-delphi.github.io/classification-by-clustering/paper/stacked-clustering.pdf))
- **Use it:** the [API reference](https://project-delphi.github.io/classification-by-clustering/api/)

![decision surfaces](https://raw.githubusercontent.com/project-delphi/classification-by-clustering/main/site/assets/img/fig_toy.png)

## Use it

```bash
pip install classification-by-clustering
# the experiment pipeline needs the research extra:
pip install "classification-by-clustering[research]"
# or the latest main from GitHub:
pip install "git+https://github.com/project-delphi/classification-by-clustering.git@main"
```

It needs Python 3.12 or newer. The package is imported as `cbc`; the project called `cbc` on PyPI is unrelated.

```python
from cbc import StackedClusterClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)

clf = StackedClusterClassifier(random_state=0)   # clusterings fit on X_tr only, no labels
clf.fit(X_tr, y_tr)                               # then a penalised linear read-out
clf.score(X_te, y_te), clf.predict_proba(X_te[:3])

# which clusterings and cell sizes does a sparse read-out on the code use?
sparse = StackedClusterClassifier(penalty="l1", features="code", random_state=0).fit(X_tr, y_tr)
sorted(sparse.attribution(), key=lambda a: -a["mass"])[:5]
Phi = sparse.codes(X_te)                          # the cluster code itself, for your own probe
```

| Parameter | Meaning |
|---|---|
| `features` | `"code"` (SCF: cluster codes only), `"raw"` (+ standardised inputs), `"local"` (default; + per-cell slopes) |
| `penalty` | `"l2"` (ridge / logistic) or `"l1"` (sparse, selects clusterings and scales) |
| `strength` | `"auto"` (selected on an inner 80/20 split, as in the paper) or a fixed C / alpha |
| `crossed` | add intersections of coarse partitions from different families (interactions) |
| `bank` | `None`/`"default"` (the paper's eight-family bank), `"random-triangle"` (closeness scores around random training points: no clustering, and usually better), `"extended"` (+ per-feature bins and feature-triple k-means), or `{family: kwargs}` |
| `granularity` | multiplies every clustering's number of cells; a list is tried and the best kept on validation |
| `class_weight` | classifier only: `"balanced"` gives every class the same total weight (C is then selected on balanced accuracy) |

Both estimators pass scikit-learn's `check_estimator` and work in pipelines and grid search.
`StackedClusterRegressor` has the same parameters except `class_weight`. The lower-level
`ClusterStackFeaturizer` is a transformer that returns the sparse code. The full reference, with
defaults, fitted attributes and examples, is the [API page](https://project-delphi.github.io/classification-by-clustering/api/)
(`api/index.qmd`).

## Reproduce

```bash
make env          # uv sync --frozen (Python 3.12, scikit-learn 1.9.1, pinned lockfile)
make smoke        # ~3 min end-to-end sanity check
make all          # data -> experiments (~10 h, resumable) -> report -> Quarto site + PDF -> verify
make serve        # live preview of site and paper at http://localhost:8000
make publish      # push the rendered site to GitHub Pages (gh-pages branch)
```

Or let Claude Code do all of it headless. It follows `prompts/reproduce.md`, may
only run `make`/`uv`/`quarto`, may write nothing but `REPRODUCTION_REPORT.md`,
and checks every number against `configs/reference_summary.json`:

```bash
./scripts/reproduce_with_claude.sh          # full
SMOKE=1 ./scripts/reproduce_with_claude.sh  # quick
```

Requirements: `uv`, [Quarto](https://quarto.org) ≥ 1.5 with TinyTeX (`quarto install tinytex`)
for the PDF, network access for the first data download. Datasets are fingerprinted (`configs/data_manifest.reference.json`).

## What's where

| Path | Contents |
|---|---|
| `src/cbc/` | library (`estimators.py`, `stack.py`, `encoders.py`, `combine.py`, `heads.py`) and research code (data, baselines, experiments, stats, report) |
| `configs/` | `full.yaml` (paper) and `smoke.yaml`; reference manifests for verification |
| `results/` | raw per-task JSON (`raw/`), aggregated CSVs, `summary.json`, run log |
| `_quarto.yml`, `index.qmd` | Quarto website and its front page |
| `tour/`, `evidence/` | the interactive tour and the results page (`index.qmd` in each) |
| `companion/` | the student guide (`index.qmd`, HTML + PDF), reusing the paper's figures and numbers |
| `_variables.yml` | every number quoted in the paper (generated by `cbc report`) |
| `paper/` | `index.qmd`, `sections/*.qmd`, `refs.bib`, `_preamble.tex`; generated `figures/`, `tables/` |
| `api/` | the scikit-learn-style API reference (`index.qmd`), checked against `get_params()` by `tests/test_api_docs.py` |
| `site/` | the shared menu and footer (`partials/`), scripts and CSS (`assets/`), vendored three.js r170; generated `data/`, `assets/img/` |
| `AGENTS.md` | conventions and invariants for agents and contributors |

## Experiments

| ID | Question | Datasets |
|---|---|---|
| toy | What do the decision surfaces look like? | spirals, moons, circles, checkerboard |
| benchmark | How does stacked clustering compare with linear, RFF, RBF SVM, kNN, MLP, RF and GBDT? Who wins where? | all 30 |
| ablation | Which families and granularities matter? | phoneme, letter, covertype, HIGGS, kin8nm, California |
| scaling | More partitions: re-seeds vs scales vs families? | letter, covertype, kin8nm, California |
| combine | Stack, merge into a consensus, or cross partitions? | 8 hard and business sets |
| random_partitions | Do random Voronoi partitions or random trees match learned ones? | 8 hard and business sets |
| label_efficiency | Do unsupervised partitions help with few labels? | letter, covertype, Fashion-MNIST, California |
| sparsity | What does an L1 read-out select along its path? | letter, covertype, California, kin8nm |
| granularity | Does the number of cells k matter? One k-means at k = 2…2048 against the bank at ×¼…×2 | 8 hard and business sets |
| extensions | Do raw inputs and axis-aware clusterings (per-feature bins, feature triples) help? | all 30 |
| balance | Does `class_weight="balanced"` help on imbalanced binary sets? | 8 imbalanced sets |
| illustrations | Random-partition kernel, kernel-identity check, linear probe and 3-D helix scenes | 2-D and 3-D toys |

Imbalanced binary business sets are scored by ROC-AUC, used both for model selection and for
reporting; the others by accuracy or R². The RBF SVM trains on at most 10,000 points.
All methods share one protocol: an inner validation split for the hyper-parameter
grid, a refit on the full training split, and a single evaluation on the held-out test
split. Statistics follow Demšar (2006): Friedman test, Nemenyi CD diagram, and
Holm-corrected Wilcoxon tests.
