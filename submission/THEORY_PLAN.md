# Theory plan: from Friday 18 December 2026, 02:00

**Goal.** Explain the paper's main finding with a theorem. Today the theory says what a random code converges to. It
does not say why stacked runs of k-means lose while a single k-means set ties. The NeurIPS and JRSS-B reports both said
that the theory misses the main finding.

**Approach.** Build the extension around one result, the **stacking theorem** (Part 1). It goes in a **second paper**
(decided 17 December), and the TMLR submission stays as it is.

**To start on Friday**, start the TMLR session first. Then open a second session and say:
> Follow `submission/THEORY_PLAN.md` from Stage 1. Stop at every gate marked T.

Nothing here has been proved in full, written into the paper or committed. The proof sketches and pilot numbers are
from 17 December, and no second reader has checked them.

## When your input is needed

| Gate | When | What you do | Blocks |
|---|---|---|---|
| **T0** | **Done** (17 December) | Nothing. All three decisions are made | – |
| **T1** | Friday, when you are up | Read the one-page summary and choose which results to keep | Any write-up |
| **T2** | After the TMLR submission (from 4 January) | Reproduce each kept proof on paper, without notes | Using it in any paper |
| **T3** | After the TMLR decision | Choose the venue for the second paper, and check its rules on AI-proposed results and on overlap with the TMLR paper | Submission |

T1 is short. T2 is the real work, and it is placed after 4 January so that it does not compete with the TMLR rewrite.

## T0: decisions

| # | Decision | Recommendation | Your answer |
|---|---|---|---|
| 1 | Where does the new theory go? | **Follow-up paper.** TMLR text unchanged | **A second paper** (17 December) |
| 2 | May the agent commit to a local branch, `theory/stacking`, without pushing? | Yes | **Yes**, local commits only |
| 3 | If credits run short, what goes first? | Keep the order of the parts below and stop anywhere | **Yes**, in that order |

**Why a second paper, and not the TMLR one:**

- TMLR's [FAQ](https://jmlr.org/tmlr/faq.html) expects that "the ideas, claims and results found in submissions are
  human-sourced". An AI assistant proposed the theorems in this plan. Disclosure would be required, but it would not
  meet that expectation.
- You must defend every proof by 30 December, and `TMLR_PLAN.md` is cutting theory to make room.
- TMLR's FAQ suggests the other route itself: a shorter paper at TMLR, then an extended one at JMLR.

**One constraint on the follow-up.** TMLR does not allow text, figures or results to be shared with a paper under
review at another archival venue. So the follow-up is not submitted anywhere until TMLR has decided.

---

## What the pilots showed

I ran rough checks before choosing the targets, on the eight exploration sets and on synthetic data. They used one seed,
1,500 fitting rows, squared loss, and a penalty chosen on the scored rows. Use them to choose what to work on, not as
results. The code was thrown away and every number must be regenerated.

| Idea | Pilot result | Verdict |
|---|---|---|
| Stacking only averages away the differences between runs, and k-means runs differ little | At every k from 8 to 512, k-means runs vary about a tenth as much as random draws (median ratio 0.09 to 0.17) | **Lead with it** |
| The same idea explains single sets and few centres | Yes in direction, see the next table | **Second** |
| k-means wins with few centres because its objective is lower | Datasets where k-means lowers the objective most are the ones where *random* centres do better (rank correlation +0.4 to +0.9, wrong sign at all four k) | **Drop this version** |
| The random code has a closed form, like a ReLU network with random weights | Within 1% for Gaussian data in 64 dimensions, but poor on most real sets (median error 0.06 to 0.44 on a cosine scale) | **Remark only** |

Lead of random centres over k-means, in share of target variance (mean of eight sets, positive favours random):

| Centres per set | 1 set | 4 sets | 12 sets |
|---|---|---|---|
| 8 | −0.022 | +0.021 | +0.042 |
| 32 | −0.009 | +0.033 | +0.052 |
| 128 | −0.004 | +0.019 | +0.025 |
| 512 | −0.001 | +0.010 | +0.013 |

This is the paper's whole pattern in one table. K-means is ahead with one small set, level with one large set, and
behind once sets are stacked.

---

## The results to aim for, in order

### Part 1: the stacking theorem (the core)

**Setting.** Fix the training data. Let G be the kernel of one centre set, and let the M sets be independent draws from
one law. This covers **both** codes: random subsets are independent draws, and so are k-means restarts, given the data.
Let Ḡ be the average kernel over that law, and V the variance of G around Ḡ.

| Claim | Proof idea | Status |
|---|---|---|
| **(a)** For any fixed reference kernel, the expected squared distance of the stacked kernel is ‖Ḡ − reference‖² + V/M. Going from 1 to M sets removes (1 − 1/M)·V and nothing else | Bias–variance identity | Sketch done |
| **(b)** On average, stacking never raises the regularised training objective, for **any convex loss**, logistic included. It never lowers the effective dimension in ridge | The optimal objective is convex in the kernel; then Jensen | Sketch done |
| **(c)** For ridge, the gap to the M → ∞ limit is at most (1/(nM))·E‖(G − Ḡ)(Ḡ + nλI)⁻¹y‖² | Resolvent identity | Sketch done |
| **(d)** If the restarts can only reach A different solutions, the stacked kernel has rank at most kA for every M. The limit kernel of random centres has full rank on any distinct inputs, in two or more dimensions, if centres can fall anywhere near the inputs | Counting; then each cone has a tip that the other cones cannot cancel | Sketch done |

**What it explains.** K-means runs have a small V, so repeating them buys little. Random draws have a large V, and
stacking removes it. The lead of random centres should therefore grow like 1 − 1/M and level off. The stored study
gives mean leads of +0.1, +1.2, +1.6 and +1.4 points for 1, 2, 4 and 8 sets, which is roughly that shape.

**What it does not say.**

- It bounds the training objective and the kernel, **not the test error**.
- Distance from the random-centre kernel is not a loss. On Higgs, k-means stays far from that kernel at k = 512 and
  still scores slightly better.
- It may not predict *which* datasets lose most. The quantity in (c) tracked the gain from stacking only slightly
  better than the number of directions did (rank correlation 0.5 against 0.1 at k = 32, 0.5 against 0.4 at 128, and
  neither at 8). Eight sets cannot settle this, so don't claim it.
- The tools are standard. The contribution is applying them to this question, and the text should say so.

### Part 2: when fitting helps (few centres)

**Claim.** A single random set has no bias but a variance of order 1/k. A k-means set has little variance but a bias
with two sources:

1. **Coarse cells.** Each centre stands in for its whole cell. Because a centroid is the cell's mean, this error is
   second order, about k^(−2/d) in d intrinsic dimensions.
2. **Equal weights on unequal cells.** Every centre counts the same, however many points it represents. This does not
   vanish as k grows. It is the finite-k form of the paper's centre-law lemma.

**Predictions that can fail.**

- K-means is ahead for small k, and the lead shrinks as k grows.
- Weighting each k-means column by the square root of its cell's share of the points removes the second source. No one
  has run this code here. If it changes the kernel but not the accuracy, the second source is harmless. The paper's
  failed H1 suggests that outcome.

**Difficulty.** Medium. The first-order version (error of order the mean distance to the nearest centre) is easy. The
second-order version needs care where the triangle code has its kink. **Fallback:** state the first-order version.

### Part 3: what random triangle codes can learn

The JRSS-B report asked this, and the response lists it as open.

| Claim | Difficulty |
|---|---|
| With many random centres, the code can fit any labels on distinct inputs (from 1d) | Done if 1(d) holds |
| In one dimension, the code can approximate any continuous function on an interval | Sketch done |
| The same in d ≥ 2 | **Open.** Time-boxed at 15 minutes. One idea: peel the support from the outside, using the fact that each cone reaches past its centre |
| Ridge reaches the usual n^(−1/2) rate with about √n·log n centres, however they are split into sets, if the target lies in the kernel's function space | Follows from Rudi & Rosasco (2017) **if** the mean distance is estimated from separate points. Say plainly that this differs from the code we run |

### Part 4: why k-means runs vary so little

- If the k-means optimum is unique and the runs reach it, V goes to 0 as n grows (Pollard's consistency result).
- If each run sees its own s·k points, V should fall towards its full-data value like 1/s. So the lead of random centres
  should grow with s and level off. The stored study agrees: level at s = 2, then +0.5, +0.7 and +1.1 points at
  s = 8, s = 32 and all the data.
- **Weak point.** Real runs stop at local optima, which this theory does not cover. **Fallback:** assume V is small, and
  report the measured values.

### Parked

- **The best law for the centres.** A referee asked for it, but the data gave H1 little support, so a theorem would
  explain an effect we don't see.
- **The closed form.** One remark, with its error on real data.
- **Test-error bounds** that separate random from fitted centres. This is the natural next question, and it is too
  large for one session.

---

## Friday's work

About an hour and a half of agent time in all. I don't know the size of your credit, so the steps are ordered by
value, and each one ends with a commit.

| Stage | Work | Time |
|---|---|---|
| **1. Set up** | Separate worktree, data path, notes file | 5 min |
| **2. Part 1** | Full proof, independent check, numerical test | 20 min |
| **3. Part 2** | Same, starting with the first-order version | 20 min |
| **4. Parts 3 and 4** | Easy claims first, then the open one for 15 minutes at most | 25 min |
| **5. Experiments** | Three small studies, below | 20 min |
| **6. Summary for T1** | One page: what is proved, what failed, what is new | 5 min |

### Stage 1: set up without disturbing the TMLR run

The TMLR experiment runs for hours from the main checkout. **Never switch branches there.** Use a second worktree:

```sh
cd /Users/ravikalia/Code/github.com/classification-by-clustering
git worktree add ../cbc-theory -b theory/stacking main
cp submission/THEORY_PLAN.md ../cbc-theory/submission/
cd ../cbc-theory && uv sync --frozen
export CBC_DATA_HOME=/Users/ravikalia/Code/github.com/classification-by-clustering/data PYTHONHASHSEED=0
```

- Proofs go in `theory/notes.md`, tests in `tests/test_theory.py`, experiments in `src/cbc/experiments/stacking.py`.
- **Commit the statements and predictions before anyone opens the held-out results.** Part 1 predicts that P2 is
  positive, Part 2 predicts that P3 is positive, and neither says anything about P1. The development results were
  already known, so this is only partly blind. Say so.
- While the TMLR run is going, run only checks that take under a minute. Stage 5 waits until it ends (16 GB laptop).

### How each proof is checked

1. Write the statement with every assumption, then the proof.
2. Give a fresh agent **only the statement**, and ask it to refute it or prove it its own way. Compare the two. At most
   two such agents per part.
3. Add a numerical test on a small example, including one that breaks each assumption.
4. Search for prior work, and write down who proved what first.
5. Mark it *proved*, *proved under a stronger assumption*, or *open*. A proof with a gap is marked open.

### Stage 5: the experiments

All are post hoc. They use the **eight exploration sets and simulated data only**. The 22 held-out sets are off limits:
the exception you approved covers the second TMLR plan and nothing else.

| Study | Question |
|---|---|
| V and bias for 1, 2, 4 and 8 sets, under the paper's protocol | Does the pilot table survive a fair choice of penalty and three seeds? |
| V against s, from 2 to all the data | Does V fall like 1/s? |
| K-means columns weighted by cell size | Does removing the second source of bias change the score? |

**The agent stops and asks you** if a proof check finds an error in Part 1, or if the first study contradicts the pilot
table. In either case the plan's main idea is wrong, and the rest should not go ahead.

## T1: what you will decide

| Result on Friday | What happens |
|---|---|
| Part 1 proved, and the first study agrees | The follow-up has its core. Draft an outline |
| Part 1 proved, but the study disagrees | The theorem stands and the explanation does not. Keep it as a remark |
| Parts 1 and 2 both hold | The follow-up answers "when does clustering help?", a better question than the current title |
| Part 1 fails | Stop. The TMLR paper is unaffected |

## Prior work to check first

Confirm each one before citing it. The first five came up in a search on 17 December. I read only search summaries, not
the papers. The last four are from memory.

| Work | Why it matters |
|---|---|
| Kumar, Mohri & Talwalkar (2009), ensemble Nyström | Averages several landmark sets, so it is closest to Part 1 |
| Chen & Yang, [arXiv 2103.04031](https://arxiv.org/abs/2103.04031) | Adds up m sub-sampling sketches. Could overlap with Part 1 |
| [arXiv 2412.05418](https://arxiv.org/abs/2412.05418), no free lunch from random-feature ensembles | One large model against many small ones, but it averages predictions, not kernels |
| Zhang, Tsang & Kwok (2008), already cited | Bounds the Nyström error by the k-means objective, so it is close to Part 2 |
| von Luxburg (2010), [clustering stability](https://arxiv.org/abs/1007.1075) | When k-means runs agree, for Part 4 |
| Lanckriet et al. (2004) | Convexity of the objective in the kernel, used in 1(b) |
| Pagès, on quantisation for numerical integration | The second-order error in Part 2 |
| Pollard (1981, 1982) | Consistency and limit law of k-means, for Part 4 |
| Rudi & Rosasco (2017), already cited | The rate in Part 3 |

My searches found no earlier statement of Part 1 for repeated clusterings. They were short, so this does not show that
it is new.

## Not in this plan

- Any change to the TMLR text, its held-out experiment or its three tests.
- New results on the held-out datasets.
- Pushing anything, or opening a pull request.
- The site, the student guide and the NeurIPS version.
