# Second analysis plan: single centre sets on the held-out data

Written on Friday 18 December 2026 at about 04:10 (US Eastern time), **before any arm below had run on a held-out
dataset**. The commit that adds this file to the public repository is its timestamp, and it was pushed before the run
started.

This plan is separate from `analysis_plan.md`. The five planned comparisons of that plan, their decision rule and
their results stay as they are. This plan adds three tests and fixes how they will be read before their results
exist.

## Why a second plan

- The first plan's primary comparison, RTC against LTC, stacks four centre sets at each k on both sides. It does not
  say whether one fitted set of centres would beat random ones.
- Two post hoc studies (`restarts` and `budget`) looked at single sets, but only on the eight exploration sets. What
  they suggest was never tested.
- The first plan reserved the 22 held-out sets for its own family and sent every later analysis to the exploration
  sets. This plan is a dated exception to that, decided by the author on 16 December 2026. The held-out sets are used
  once more, for the three tests below and nothing else.

## What had been seen when this was written

Listed in full for honesty.

- **The development results for all three tests.** On the eight exploration sets, three seeds each, as
  wins/ties/losses and the Hodges–Lehmann estimate with its 95% interval, in points:
  - one large random set minus one large k-means set (P1): 4/0/4, +0.06 [−0.43, +0.80];
  - the random lead with four sets at each k, minus the lead with one large set (P2): 7/0/1, +0.97 [−0.16, +2.31];
  - one k-means set of 8 minus one random set of 8 (P3): 7/0/1, +1.84 [−0.26, +4.28].
- **Rough pilots on 17 December 2026.** Pilots for a separate theory project looked at the questions of P2 and P3
  again, on the same eight exploration sets. They pointed the same way. No held-out data were used.
- **The stacked arms on these 22 datasets.** So half of P2 is not blind.
  - RTC against LTC in the benchmark, the first plan's primary comparison: 17/2/3, +0.83 [+0.42, +1.25], Holm sign
    p = 0.010.
  - The same two codes in the landmarks check, one seed, on at most 20,000 training rows as here: 16/3/3,
    +0.66 [+0.29, +1.12].
- **What had not been seen.** No score of a single-set arm (`one-random`, `one-learned`, `random-8`, `learned-8`) on
  a held-out dataset had been seen, printed or stored. P1 and P3 are blind, with two things to declare:
  - A unit test added on 16 December 2026 runs the two 8-centre arms on iris, seed 0, each time the tests run. It
    checks only the shape of the output and discards the scores. With that exception, no single-set arm had run on a
    held-out dataset.
  - Single k-means partitions with a hard one-hot code had run on held-out sets, as a benchmark baseline and in the
    granularity study. They use no triangle code and have no random counterpart, so they are not the arms tested here.
- **The trial run.** Before this file was committed, the new experiment code was run on three exploration sets
  (kin8nm, loss reserving and phoneme). It reproduced their stored results exactly. It loaded no held-out dataset.

**Who did what.** An AI assistant proposed these three comparisons, drafted this file from the author's decisions and
wrote the code. The author chose to run them, settled the rules and the margin on 16 December 2026, and wrote the
hypotheses below on 17 December 2026. On 18 December 2026, before this file was committed, the author also settled
how a failed P1 is read (the sign-test rule under P1 below). The assistant had proposed it with two alternatives.

## Data and protocol

- **Datasets.** The 22 held-out sets of the first plan. The eight exploration sets are not used.
- **Arms.** Six triangle codes in the clustering space (standardised inputs, reduced to 64 principal components when
  wider), each read out by the same L2 model under the final protocol of the first plan, Amendment 1 included.

  | Arm | Centres |
  |:--|:--|
  | `random@4` | four independent draws of k random training points at each k in {8, 32, 128, 512} (RTC) |
  | `learned@4` | four full-Lloyd k-means runs at each k (LTC) |
  | `one-random` | one set of K = min(2,720, n/4) random training points |
  | `one-learned` | one full-Lloyd k-means run with the same K |
  | `random-8` | one set of 8 random training points |
  | `learned-8` | one full-Lloyd k-means run with k = 8 |

  - n is the number of training rows used: at most 20,000, a stratified subsample on larger sets. The test split is
    untouched.
  - A value of k enters the stacked arms only if n is at least 4k, as everywhere in the paper.
  - The two 8-centre arms are repeated with three independent centre sets per seed, and the three scores are
    averaged.
  - The code is `src/cbc/experiments/heldout_controls.py`. It calls the centre and read-out code of `restarts` and
    `budget` without changing it, and writes to its own results folder.
- **Seeds.** 160 tasks. A task is one dataset and one seed, and it runs all six arms.
  - Seeds 0 to 9 on the ten sets whose training split is too small for one set of 2,720 centres: iris, wine, breast
    cancer, digits, spirals, diabetes, friedman1, Taiwan bankruptcy, audit risk and Dow Jones.
  - Seeds 0 to 4 on the other twelve.
- **Score.** Each dataset's primary metric on the test split, averaged over its seeds. Differences are in points
  (×100). Each test has one difference per dataset, 22 in all.
- **Completeness.** Every test uses all 22 datasets, each with all its seeds. A crashed task is rerun as it is.
- **Convergence.** The iteration count of every final fit and validation path is recorded, as in Amendment 1 of the
  first plan. Any fit at the 20,000-iteration limit is reported.

## Hypotheses

The author's expectations, in the author's words, final on 17 December 2026.

- **P1.** I expect a large random set to perform similarly to a large k-means set, because with so many
  centres distributed across the data, random sampling should already provide reasonable coverage, leaving limited room
  for careful placement to improve performance. I'd be wrong if: random performs more than half a point worse than k-means.
- **P2.** I expect the random advantage over k-means to increase when four sets are stacked rather than using one
  large set, because repeated k-means runs on the same data may produce relatively similar solutions, whereas independent random
  draws may provide greater diversity. I'd be wrong if: the random-versus-k-means performance gap does not increase with
  stacking.
- **P3.** I expect k-means to outperform random selection with only eight centres, because random selection risks
  leaving important regions of the data poorly represented, whereas k-means explicitly optimises centre placement to
  improve coverage. I'd be wrong if: random selection matches or outperforms k-means under this configuration.

## Tests and decision rules

The statistics are those of the first plan, computed by the same code:

- the Hodges–Lehmann estimate with its exact 95% interval;
- the two-sided exact sign test. A difference below 10⁻⁹ points in absolute value is a tie and is left out;
- the Bayesian signed-rank test (Benavoli et al. 2017) with a region of practical equivalence of ±0.5 points and prior
  weight 0.5 at zero.

### P1, the primary test: are random centres good enough?

- **Difference.** `one-random` minus `one-learned`. Both arms have the same number of columns on every dataset.
- **Not worse.** Random centres are *not worse* if, and only if, both of these hold:
  1. the lower end of the 95% Hodges–Lehmann interval is above −0.5 points;
  2. the Bayesian signed-rank test gives P(practically worse) ≤ 0.05, where "practically worse" means worse by more
     than 0.5 points.
- **Practically equivalent.** If random centres are not worse, they are also *practically equivalent* if the first
  plan's equivalence rule holds: P(equivalent) ≥ 0.95, and the 95% Hodges–Lehmann interval lies inside [−0.5, +0.5].
- **If "not worse" fails.** k-means is *clearly better* if, and only if, the sign test gives p < 0.05, more datasets
  favour k-means than random centres, and the Hodges–Lehmann estimate is negative. This is the first plan's decision
  rule for a difference. Otherwise P1 is *unresolved*.
- P1 is the only primary test, so its p-value is not corrected.

P1 asks "not worse" and not "equal" because the claim is that centres *need not* be learned. If random centres turned
out 0.6 points better, the claim would still hold, yet an equivalence test would fail.

### P2 and P3, the secondary tests

| | Question | Difference (one per dataset) |
|:--|:--|:--|
| **P2** | Does stacking cause the loss? | (`random@4` − `learned@4`) − (`one-random` − `one-learned`) |
| **P3** | Does fitting help when centres are few? | `learned-8` − `random-8` |

- **Rule, the same for both.** The hypothesis *holds* if, and only if, the sign test's p-value is below 0.05 after
  Holm's correction, more datasets have a positive difference than a negative one, and the Hodges–Lehmann estimate is
  positive. Otherwise it *fails*: no difference was shown, whatever the point estimate says.
- Holm's correction is applied across P2 and P3 together.

## Sensitivity checks

Fixed now. Each repeats the three tests on fewer datasets, with Holm's correction recomputed inside the check. They
are reported next to the main results and never replace them.

1. Without the seven easy sets: iris, wine, breast cancer, digits, spirals, diabetes and friedman1 (15 datasets left).
2. Without Dow Jones and the airline delays, whose random split ignores time (20 datasets left).

## Descriptive only, never used as a test

- **RTC against one large k-means set** (`random@4` minus `one-learned`). It is not a fair test: on the ten small
  sets RTC has more columns than the one large set (672 against 359 on digits, for example). P1 matches the columns
  everywhere.
- Per-dataset differences with their seed-to-seed standard errors, wins/ties/losses, means, the Wilcoxon signed-rank
  test, and P(worse), P(equivalent) and P(better) for every test.
- The two diagnostics of `restarts`: the principal directions that hold 99% of a code's variance, and the alignment
  between the kernels of the four stacked sets.

## What the paper will say

Fixed now, so the wording cannot drift once the results are known.

| Result | What the paper says |
|:--|:--|
| P1 not worse | "Random centres are not worse than fitted ones by more than half a point." The title stands |
| P1 also equivalent | "Practically equivalent" |
| P1 fails, and k-means is clearly better | The answer reverses: cluster once, don't stack. The title, abstract and conclusion change |
| P1 unresolved | The claim narrows to stacked runs, and the conclusion says that single sets are unresolved |
| P2 holds | "The loss comes from stacking repeated runs" |
| P2 fails | The stacking explanation leaves the abstract and stays only as a development-set observation |
| P3 holds | "Fitting helps when centres are few" |
| P3 fails | That sentence leaves the abstract and conclusion |

## What is not changed after the results

- None of the following changes once the results are seen: the three tests, their decision rules, the 0.5-point
  margin, the region of practical equivalence, the arms, the datasets, the seeds, each dataset's metric, the
  sensitivity checks, or the wording above.
- Any change to the method before the run is complete needs a dated amendment in this file, approved by the author
  before it is made.
- Any analysis added later is labelled *post hoc*.
- The results are reported whichever way they come out, including where they go against the hypotheses.
