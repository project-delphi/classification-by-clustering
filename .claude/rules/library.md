---
paths:
  - "src/cbc/estimators.py"
  - "src/cbc/encoders.py"
  - "src/cbc/stack.py"
  - "src/cbc/combine.py"
  - "src/cbc/heads.py"
  - "src/cbc/__init__.py"
  - "api/**"
  - "tests/test_core.py"
  - "tests/test_api_docs.py"
---

# Library code: encoders, banks, read-outs, estimators

- **Adding a clustering family** takes five steps:
  1. Subclass `Encoder` in `encoders.py`, with `fit(X, rng)` and `transform(X) -> list[Block]`.
  2. Register it in `FAMILIES`.
  3. Add it to `DEFAULT_BANK` in `stack.py`.
  4. Add it to `style.FAMILY_GROUP` and to the ablation `FAMS` list in `experiments/ablation.py`.
  5. Add a test in `tests/test_core.py`.

  `DEFAULT_BANK` *is* the paper's method, so changing it changes the headline numbers. Rerun the affected
  experiments afterwards (invariant 5 in AGENTS.md).
- **Controls.** `random-voronoi` and `random-trees` are registered in `FAMILIES` as controls. They are not in
  `DEFAULT_BANK`.
- **Raw-space encoders.** Every other code is built in the PCA space. Encoders with `space = "raw"` (the axis-aware
  `marginal` and `subspace` families) instead get the standardised raw inputs. They are only in `EXTENDED_BANK`, so
  the default bank and its numbers are unchanged, and `crossed=True` skips them.
- **Estimator API.** The README promises that both estimators pass scikit-learn's `check_estimator`, but no test runs
  it, so check by hand after an API change. `tests/test_api_docs.py` checks that `api/index.qmd` lists every
  constructor parameter with its real default. When you change a parameter or a default, update `api/index.qmd` in
  the same change.
- **Core dependencies only.** `from cbc import StackedClusterClassifier` must work with numpy, scipy, scikit-learn,
  joblib and threadpoolctl alone. pandas, matplotlib, pyarrow and pyyaml belong to the `research` extra. Keep them
  out of these modules.
- **scikit-learn 1.9.**
  - `LogisticRegression(penalty=...)` is deprecated, so use `l1_ratio`.
  - L1 logistic uses LIBLINEAR one-vs-rest (`heads.SparseLogistic`), which is about 30× faster than saga on sparse
    codes.
- Spectral clustering may warn "graph is not fully connected" on small or odd data. The warning is harmless.
