---
paths:
  - "src/cbc/report.py"
  - "src/cbc/report_v6.py"
  - "src/cbc/style.py"
  - "src/cbc/stats.py"
  - "src/cbc/metrics.py"
  - "_variables.yml"
  - "paper/figures/**"
  - "paper/tables/**"
  - "site/data/**"
  - "site/assets/img/**"
---

# Report: results to figures, tables and numbers

- **Outputs are generated.** `cbc report` writes all of these:
  - `_variables.yml`
  - `paper/figures`, `paper/tables`
  - `site/data`, `site/assets/img`
  - `results/*.csv`, `results/summary.json`

  To change an output, fix the code here and run `make report`. Never patch the output itself.
- **A new number in text.** Emit it into `_variables.yml` from `report.py`, then cite it as `{{< var Name >}}`.
- **A figure.** Write a `fig_*` function in `report.py` that saves through `save()`. That writes both
  `paper/figures/*.pdf` and `site/assets/img/*.png`.
- **A table.** Write it twice:
  - `*.tex`, a raw tabular for the two-column PDF. Markdown tables become `longtable`, which fails in two-column mode.
  - `*.md`, a pipe table for HTML.

  The `.qmd` picks one with `content-visible when-format`.
- **Wide rows.** `report_v6.split_wide` swaps a v5 row for the wide row of the same (dataset, seed, method). Methods
  the wide parts did not rerun keep their v5 rows. The replaced v5 rows feed the grid-sensitivity table.
- **Incomplete seeds.** `report_v6.complete_seeds` drops every (dataset, method) that has fewer than the usual number
  of seeds, or that mixes wide and v5 seeds. A part that is still running then shows as missing, not as a mean over
  fewer or mixed seeds.
- **Fixed by the analysis plan.** `PLANNED_PAIRS`, `LM_HO_PAIRS` and `ROPE` are fixed by `reviews/analysis_plan.md`
  (invariant 8 in AGENTS.md).
- **Statistics** follow Demšar (2006): Friedman test, Nemenyi CD diagram and Holm-corrected Wilcoxon tests. v6 adds
  Hodges-Lehmann intervals, the sign test, the Bayesian signed-rank test and DerSimonian-Laird random effects.
- **Plotting only.** Plotting code does no fitting. Colours and markers come from `style.py`, whose palette is
  checked for colour-vision deficiency.
