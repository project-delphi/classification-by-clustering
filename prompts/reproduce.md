# Task: reproduce "Clustering Features Without Clustering" end to end

You are running headless (`claude -p`) inside the `classification-by-clustering`
repository. Your job is to **reproduce the paper's results from scratch, verify
them, and report**. Read `AGENTS.md` first; it is the source of truth for how this
repository works.

## Ground rules

- Do not edit anything under `src/`, `configs/`, `paper/sections/`, `companion/`, `tour/`, `evidence/` or `site/`,
  nor `index.qmd`, to make numbers or worded verdicts match. If something fails, diagnose it, and only fix *environmental*
  problems (missing tool, network hiccup, path issue). Record every deviation.
- Never delete `results/raw/` unless the instructions below say so. The runner is
  resumable: re-running a failed `make` target continues where it stopped.
- Long commands: run them with a generous timeout (the full experiment suite takes
  about 10 hours on a 10-core laptop). Prefer running `make experiments` in the
  background and polling `results/run.log` sparingly (every ~10 minutes).
- Use only the Makefile targets and `uv run cbc ...` commands. No ad-hoc scripts
  that write into `results/`, `paper/` or `site/`.

## Steps

1. **Environment.** Record `uname -a`, `uv --version`, `quarto --version` and the
   number of CPU cores. Run `make env`, then `make test`. Stop and report if tests
   fail.
2. **Smoke test.** `make smoke`. It must finish without failed tasks.
3. **Data.** `make data`. Compare the printed fingerprints with
   `configs/data_manifest.reference.json` (the command reports mismatches). An
   upstream data change is a finding, not a reason to stop: note which datasets
   differ and continue.
4. **Experiments.** Fresh reproduction: move any existing results aside first with
   `mv results results_previous_$(date +%Y%m%d)`. Then run
   `make experiments 2>&1 | tee -a results/run.log` (create `results/` first).
   If any task fails, re-run `make experiments` once (the runner resumes). Report
   tasks that still fail.
5. **Report, paper, site.** `make report`, then `make paper` (Quarto renders the site, the
   HTML paper and the PDF into `_site/`).
6. **Verify.** `make verify`. This compares every benchmark cell (dataset ×
   method mean score) with `configs/reference_summary.json` at tolerance 0.015.
7. **Write `REPRODUCTION_REPORT.md`** at the repository root containing:
   - environment details and wall-clock time per step;
   - data fingerprint status;
   - the `make verify` verdict and every mismatch, with a one-line hypothesis each
     (e.g. thread-count non-determinism in k-means, upstream data change);
   - whether the paper's headline claims (the abstract and "What we learned" in the Discussion) still
     hold, judged against `results/benchmark_mean.csv`, `results/wilcoxon_scf_local.csv`
     and the figures in `paper/figures/`. Quote the numbers you compared.
   - any deviation from these instructions.

Finish with a one-paragraph summary as your final message: reproduced / partially
reproduced / not reproduced, and why.
