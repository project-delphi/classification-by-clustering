# Analysis plan for the v6 confirmatory results

Written on Saturday 12 December 2026 at about 13:15 (US Eastern time), while the converged-solver refit was running
(41 of 237 classification tasks done). It fixes how the held-out results will be reported **before** they are
known, so the framing cannot be chosen after seeing them. The tests below are already coded in
`src/cbc/report_v6.py` and `src/cbc/report.py` (`PLANNED_PAIRS`, `LM_HO_PAIRS`, `ROPE`). This note adds the
decision rules and the reporting commitments.

## What had been seen when this was written

Listed in full for honesty.

- **Old-tolerance results.** The wide-grid results at the old L-BFGS tolerance (1e-4) for 17 complete datasets,
  14 of them held out. These were summarised informally: RTC − LTC positive on most sets, Nyström and RFF ahead of
  RTC on most. They are superseded and archived in `results/archive/v6_tol1e-4/`.
- **Converged results, per dataset.** RTC, LTC, Nyström, RFF and SCF on three held-out sets: miniboone,
  diabetes130 and (partly) airlines. With converged fits, RTC − LTC shrank but stayed positive on miniboone and
  diabetes130, and Nyström moved ahead of RTC on both.
- **Since then, health checks only.** Failures, and iterations against the cap.
- **The diagnosis that led to the solver fix.** One Nyström fit on fremtpl and tolerance checks on phoneme,
  digits, breast_cancer and spirals.

## Data and protocol

- **Datasets.** 30 in all.
  - Exploration (8): phoneme, letter, covertype, higgs, kin8nm, california, credit_default, cas_reserving. Used
    to develop ideas; *descriptive only*.
  - Held-out (22): the rest. The confirmatory family is tested on these.
  - Sensitivity analysis: the held-out family is repeated without the three split-sensitive sets (dow_jones,
    cas_reserving, airlines).
- **Score.** Each dataset's primary metric (accuracy, ROC-AUC or R²) on the untouched test split, averaged over
  its seeds. Differences are in points (×100).
- **Protocol (v6).** Applies to every method in the planned comparisons.
  - Nine-value L2 penalty paths; ridge solved exactly.
  - Kernel bandwidths on a grid around the median-distance heuristic (63 candidates against the triangle codes'
    9).
  - Ties broken by validation log-loss.
  - L2 logistic fits by L-BFGS to tolerance 1e-6, at most 20,000 iterations (5,000 until Amendment 1),
    warm-started along the path.
  - The iteration count of every final fit is recorded, and (from Amendment 1) the largest count and the
    number of fits at the cap on each validation path. Any fit at the cap is reported.
  - Methods outside the planned comparisons keep their own protocol, and are labelled as such: L1, SVM, MLP and
    tree methods, and the published-default models.

## Primary (confirmatory) analysis

- **The family.** The five planned comparisons on the 22 held-out sets:
  1. RTC vs LTC: centre placement only.
  2. RTC vs SCF: centres and the make-up of the bank.
  3. RTC-local vs SCF-local: as above, with raw and gated terms.
  4. RTC vs Nyström: activation, whitening, landmarks and grid.
  5. Linear on the 64-d projection vs Linear: a sanity check of the projection.
- **Tests.**
  - The primary test is the two-sided exact sign test on the per-dataset differences, with Holm's correction
    across the five.
  - A second test is the Wilcoxon signed-rank test (zero differences split), also Holm-corrected.
  - Both come with the Hodges–Lehmann estimate and its exact 95% interval.
- **Decision rule.** A comparison supports a difference in direction X if, and only if, its Holm-corrected
  sign-test p-value is below 0.05 and the Hodges–Lehmann estimate has sign X. Otherwise we say that no difference
  was shown, whatever the Wilcoxon test or the point estimate says.

## Secondary analyses (pre-specified)

- **Practical equivalence.**
  - Bayesian signed-rank test (Benavoli et al. 2017), region of practical equivalence (ROPE) ±0.5 points, prior
    weight 0.5 at zero. We report P(worse), P(equivalent) and P(better).
  - We call two methods *practically equivalent* only if P(equivalent) ≥ 0.95, **and** the 95% Hodges–Lehmann
    interval lies inside [−0.5, +0.5].
  - If only one condition holds, we report the numbers and make no equivalence claim.
- **Descriptive summaries**, never used as tests:
  - a DerSimonian–Laird random-effects mean;
  - the count of sets where the difference exceeds 2 standard errors;
  - all-30-set versions of the family.
- **Scaling controls.** RTC vs LTC with per-column standardisation and with block Frobenius scaling, on the
  held-out sets, with the same tests. Reported next to the main RTC vs LTC row.
- **Landmark (mechanism) family.** The pairs in `LM_HO_PAIRS` on the held-out sets, one seed, with the same tests
  and Holm across that family. The hypotheses H1–H6 are judged as stated in the theory section, with their
  intervals.

## Reporting commitments

1. **Abstract and introduction.**
   - They state the primary RTC vs LTC result as the decision rule gives it.
   - If superiority is not shown, they say so, and then give the equivalence result (or say that it too is
     inconclusive).
   - The paper's answer to its title question rests on that.
2. **The solver fix.**
   - Reported in full: why it was made (the collapsed Nyström fit), and what it did.
   - A protocol-sensitivity table decomposes each planned comparison on the classification sets into narrow grid
     (v5) → wide grid at tolerance 1e-4 (archived) → wide grid converged (final).
   - It states which methods gained most.
3. **Where RTC stands.** RTC's standing against the Gaussian kernels (Nyström, RFF), gradient boosting and the
   foundation models is reported as measured, including where RTC loses.
4. **What is not changed after the results.** None of the following changes once the results are seen: the
   family, the decision rule, the ROPE, the equivalence thresholds, the exploration and held-out split, each
   dataset's metric, or the seeds.
   - Any analysis added later is labelled *post hoc*.

## Amendment 1 (13 December 2026, about 04:45): iteration limit raised to 20,000

- **What prompted it.** The health checks found 25 final fits at the 5,000-iteration cap: 22 on covertype at
  C = 10³ or 10⁴, 1 on airlines at C = 10⁴, and 2 on phoneme (whitened triangle code with the q² centre law) at
  C = 10³ and 10⁴.
- **The check.** Covertype, seed 0, RTC features. Each capped fit was continued from where it stopped. At C = 10⁴
  it needed about 9,600 iterations in all; the training objective fell from 0.3743 to 0.3555 and test accuracy
  rose by 0.55 points. At C = 10³ it needed about 5,600; the objective was unchanged to three decimals and test
  accuracy moved by −0.2 points. Covertype is an exploration set; no held-out comparison was looked at.
- **The change.** The cap is now 20,000. The audit also records each validation path's largest iteration count
  and its number of fits at the cap, because a path fit stopped early can change which penalty is selected
  without leaving a trace in the final fit.
- **What was rerun.** Fits that converged below 5,000 iterations are unchanged by a higher cap, so only results
  that could contain a capped fit were rerun. That means all 21 finished results on covertype and airlines, and
  the 2 phoneme results with a capped fit, all moved to `results/archive/v6_cap5000/`.
- **The limitation.** 70 results on other datasets were finished under the 5,000 cap before the path audit
  existed. None of their final fits reached the cap, but whether a validation-path fit did is not recorded. The
  paper says so.
- **What it does not change.** The decision rule, the family, the ROPE, the thresholds and the split are as
  above.
