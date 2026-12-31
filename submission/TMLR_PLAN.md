# TMLR plan: from Friday 18 December 2026, 02:00

**Goal.** Submit a shorter paper whose main claim is tested on held-out data, and which you can defend line by line.
TMLR reopens on **Monday 4 January 2027**. Submission is rolling, so if a stage slips, move the date. Don't skip it.

**To start on Friday**, open a session in this repository and say:
> Follow `submission/TMLR_PLAN.md` from Stage 1. Stop at every gate marked YOU.

## When your input is needed

"Blocks" means the agent stops and waits. Nothing is assumed from silence.

| Gate | When | What you do | Blocks |
|---|---|---|---|
| **YOU-0** | **Done** (17 December) | Nothing. Your OpenReview profile is active | – |
| **YOU-1** | **Done** (17 December) | Nothing. The decisions and your three hypotheses are in | – |
| *none* | Fri 02:00 until the run ends | Nothing. You can sleep | |
| **YOU-2** | Fri 18 Dec, when you are up | Read the results and confirm which outcome row applies | All writing |
| **YOU-3** | Sat 19 – Sun 27 Dec | Rewrite the abstract, introduction, Section 6.2, discussion and conclusion yourself | The final build |
| **YOU-4** | By Tue 29 Dec | Check every proof and citation by hand | The defence session |
| **YOU-5** | Wed 30 Dec | Defence session: the agent questions you as a sceptical editor | Submission |
| **YOU-6** | From Mon 4 Jan | Final read, then submit on OpenReview | – |

---

## YOU-1: decisions before the run

**Complete.** Decisions answered on 16 December 2026, hypotheses written on 17 December (below the table of tests).

| # | Decision | Recommendation | Your answer |
|---|---|---|---|
| 1 | Use the 22 held-out datasets for a second plan? Rule 8 in `AGENTS.md` currently forbids it | Yes, as a separate dated plan. The five v6 comparisons stay untouched | **Yes, as a second plan** |
| 2 | Hypotheses and decision rules | Start from the proposal below. Change what you disagree with | **Rules settled:** P1 asks "not worse", margin 0.5 points; P2 and P3 both included. **Wording final**, 17 December |
| 3 | Seeds | 10 on the 10 small sets, 5 on the other 12 (160 tasks) | **10 and 5, as recommended** |
| 4 | May the agent commit the plan and push it to the **public** repository before the run? | Yes. The public timestamp shows that the plan came first | **Yes**, the analysis plan only, on a new branch. Not this file |
| 5 | Remove Appendices H and I from the TMLR and journal PDFs? | Yes. The public long version keeps Appendix I's studies | **Remove both** |
| 6 | Two statements rest on Appendix I: dropping single families (6.5), and useless inputs (Discussion). Drop them, or rerun the studies? | Drop both | **Drop both** |

### The three tests (rules settled on 16 December)

All arms use the triangle code, the L2 read-out and the final protocol, with at most 20,000 training rows. "One large
set" has min(2,720, n/4) centres.

| | Question | Comparison | Rule |
|---|---|---|---|
| **P1, primary** | Are random centres good enough? | One large random set against one large k-means set | **Not worse** if the lower end of the 95% Hodges–Lehmann interval is above −0.5 points **and** the Bayesian signed-rank test gives P(practically worse) ≤ 0.05. Also **practically equivalent** if the v6 equivalence rule holds |
| **P2, secondary** | Does stacking cause the loss? | The random lead with four sets at each k, minus the lead with one large set | Corrected sign test p < 0.05 and a positive estimate |
| **P3, secondary** | Does fitting help when centres are few? | One k-means set of 8 against one random set of 8 (three draws per seed) | Corrected sign test p < 0.05 and a positive estimate |

- P2 and P3 are Holm-corrected together. P1 is the only primary test.
- Descriptive only, no test: RTC against one large k-means set. See the second correction below.
- Sensitivity checks, fixed now: without the 7 easy sets, and without Dow Jones and the airline delays.

**Your wording.** What you expect, and why:

*Final, 17 December. Your words, with three small changes that you approved: a typo and the half-point margin in P1, and
"one large set" in P2. Copy them into `reviews/analysis_plan_2.md` exactly as they stand.*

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

**Why P1 asks "not worse" and not "equal".** Your claim is that centres *need not* be learned. If random centres turned
out 0.6 points better, the claim would still hold, yet an equivalence test would fail.

### Two corrections to what I told you on 16 December

1. **The odds I gave were too optimistic.** They ignored most of the variation between seeds, which is large here.
2. **I called "RTC against one large k-means set" the most direct answer to the title. It is not a fair test.** On the
   10 small held-out sets, RTC has more columns than the one large set (672 against 359 on Digits, for example). P1
   matches the columns everywhere.

Revised odds, simulated with the proposed seeds and a deliberately high noise level. They are rough:

| Test | If the truth is like the development sets | If the truth is less kind |
|---|---|---|
| P1 not worse | 94–100% | 74% (random really 0.2 points worse) |
| P2 | about 70%, before correction | about 30% |
| P3 | 80–90%, before correction | not simulated |

P2 is the weak one. If it fails, the stacking explanation leaves the abstract (see the outcome table at YOU-2).

### What the new plan must admit

- The development results for all three tests were known before it was written.
- On 17 December, rough pilots for `THEORY_PLAN.md` looked at P2 and P3 again, on the same eight development sets. They
  pointed the same way. No held-out data were used.
- RTC against LTC had already been seen on these 22 datasets, so **half of P2 is not blind**. P1 and P3 are: no
  one-set arm has ever been run on them.
- An AI assistant proposed these comparisons. The footnote on page 1 and the statement in Appendix J must say so.

---

## Stage 1: prepare and launch (agent, Fri 02:00, about 15 minutes)

**Done, Friday 18 December.** The run started at 04:11.

- The plan is commit `9ba2a58` (04:10), pushed alone on `revision/heldout-controls`. The code is commit `9308705`,
  local only.
- **One rule was missing and you settled it before the push:** if P1 fails, k-means is "clearly better" by the v6
  sign-test rule (p < 0.05, more sets favour k-means, negative estimate). Otherwise P1 is "unresolved".
- **One correction to "no one-set arm has ever been run on them":** a unit test from 16 December runs the two
  8-centre arms on iris, seed 0, and checks only the shape of the output. The analysis plan declares it.
- The trial matched the stored results exactly on kin8nm, loss reserving and phoneme.
- The log is `results/run_v7.log`. `results/run_v7.done` appears when the run ends.
- **Paused at your request at 05:15** with 30 of 160 tasks finished and none failed. A scheduled task resumes it at
  11:15 with the same command (log: `results/run_v7_resume.log`). The four tasks in flight are rerun from the start.

1. Create the branch `revision/heldout-controls` from `main`.
2. Put your text from YOU-1 into `reviews/analysis_plan_2.md`, with the date, what had been seen, the arms, seeds,
   rules and outcome table. Add the exception to rule 8 in `AGENTS.md`.
3. **Commit the plan on its own and push it before any code runs on a held-out dataset.** Only that file was approved
   for pushing. The `AGENTS.md` change and the code are committed locally and stay unpushed until the pull request.
4. Add `src/cbc/experiments/heldout_controls.py`:
   - It reuses `restarts.centre_sets` and `budget`'s k = 8 arm, and writes to its own results folder, so the
     development tables cannot change.
   - Arms: `random@4`, `learned@4`, `one-random`, `one-learned`, `random-8`, `learned-8`.
   - Register it, add its block to `configs/full.yaml`, and add `configs/run_v7_heldout.yaml` (4 workers, 2 threads).
5. Code the three rules in the report, with unit tests for "not worse", "equivalent" and "unresolved".
6. Run `make test` and `make lint`, then a trial on **development sets only** (kin8nm, loss reserving), whose numbers
   should be close to the stored ones. Commit.
7. Check that the laptop is on power with the lid open, and launch:
   ```sh
   screen -dmS heldout caffeinate -ims env PYTHONHASHSEED=0 \
     uv run cbc run --config configs/run_v7_heldout.yaml
   ```

**The agent stops and asks you** if the trial disagrees with the stored results, or if your rules are ambiguous.

## Stage 2: the run (laptop, about 2–5 hours)

- The estimate comes from stored run times. Expect it to end between 05:00 and 08:00. Fashion-MNIST is the slowest
  set and may run past that.
- **Laptop:** on power, lid open, no other heavy work.
- Progress reports come every 20 tasks or so, plus any failure. They cover counts and failures only, not scores.
- The run is resumable: if it stops, the same command continues it.
- A crashed task is rerun as it is. Any change to the method needs a dated amendment and your approval.

## Stage 3: results (agent, about 10 minutes)

**Done, Friday 18 December, 14:10.** The run resumed at 12:10 and ended at 13:55.

- All 160 tasks finished, none failed, every dataset has its seeds, and no fit reached the iteration limit.
- Verdicts by the coded rules: **P1 not worse** (not "equivalent"), **P2 holds**, **P3 fails**. Both sensitivity
  checks give the same three verdicts.
- Tables: `paper/tables/heldout_controls*.md`. Variables: `Hc*` in `_variables.yml`.
- Local commits, not pushed: `817ef48` (results) and `ac54f2c` (report).
- YOU-2 was confirmed on Saturday 19 December (see below).

1. Check that all 160 tasks finished, that no fit reached the iteration limit, and that every dataset has its seeds.
2. Run `make report`. Add the new table and its `_variables.yml` entries.
3. Give you one page: the three verdicts, per-dataset differences, both sensitivity checks, and anything odd.

## YOU-2: confirm the outcome

**Confirmed by you, Saturday 19 December, 12:45.** The rows that apply: **P1 not worse** (not "equivalent"),
**P2 holds**, **P3 fails**.

Read the one-page result and confirm the rows that apply. They are fixed now, so the wording cannot drift afterwards.

| Result | What the paper says |
|---|---|
| P1 not worse | "Random centres are not worse than fitted ones by more than half a point." The title stands |
| P1 also equivalent | "Practically equivalent" |
| P1 fails, and k-means is clearly better | The answer reverses: cluster once, don't stack. Change the title, abstract and conclusion |
| P1 unresolved | The claim narrows to stacked runs, and the conclusion says that single sets are unresolved |
| P2 holds | "The loss comes from stacking repeated runs" |
| P2 fails | The stacking explanation leaves the abstract and stays only as a development-set observation |
| P3 holds | "Fitting helps when centres are few" |
| P3 fails | That sentence leaves the abstract and conclusion |

Every row can be published at TMLR, which asks whether the claims match the evidence.

## Stage 4: cuts (agent, Friday after YOU-2, about 15 minutes)

**Done, Saturday 19 December, 13:20.** Local commits only. The draft is `submission/tmlr-submission.pdf`
(36 pages, was 39).

- Appendices H and I are out of the TMLR and journal builds. The three broken references are fixed, and the two
  statements that rested on Appendix I are gone (decision 6).
- The centre-law lemma, the k-means density paragraph and H1 are in Appendix A. Section 4 keeps three sentences.
- Table 1 shows H2, H3, H4, H6 and P1-P3. P1 takes the place of H5.
- The protocol section has the second plan and its rules. Appendix F has its details, what had been seen, the
  sensitivity table and the per-dataset table. The verdict table is Table 3, in Section 6.2.
- The studies table lists nine studies, all under the final protocol.
- **In your sections the agent changed only this:** the clause on 8 centres left the abstract and the sentence on few
  centres left the conclusion (P3 fails); the sentence on useless inputs left the discussion (decision 6);
  limitation 3 in the discussion was corrected; Section 6.2 got Table 3, a corrected scope sentence and a comment
  that lists the variable names.
- **Length.** The main text fills exactly 12 pages and "References" starts on page 13. Stage 5 wants page 12 or
  earlier, so the rewrite of Section 6.2 has to save a few lines.
- The supplement builds with both plans and passes the anonymity check. `NEURIPS_PLAN.md` says its page map is out
  of date.

1. **Appendix I:** drop the `../paper/sections/appendix.qmd` include from `tmlr.qmd` and `journal.qmd`.
   **Appendix H:** remove "Many targets on one table" from `sections/appendix.qmd`.
2. Fix the three references that this breaks: `results.qmd` (`@sec-app-ablation`), `discussion.qmd` (`@sec-noise`) and
   `setup.qmd` (`@sec-appendix`). Remove the first-protocol studies from the studies table and add the new one.
3. Move the centre-law theory to Appendix A (Lemma 4.1, the k-means density paragraph, H1). Leave one sentence saying
   that the prediction got little support.
4. Merge H5 with P1, because they ask the same question. Show only the hypotheses that the main text tests.
5. Correct every sentence that the new run makes false, for example "ran on the exploration sets" in `setup.qmd` and
   "We compared single sets only on the exploration sets" in `discussion.qmd`.
6. Add `reviews/analysis_plan_2.md` to `scripts/make_supplement.py`.
7. Render all PDFs. The NeurIPS build must still compile, but it is not trimmed. Note in `NEURIPS_PLAN.md` that its
   page map is out of date.

You get a draft PDF and a list of what moved.

## YOU-3: rewrite the core text yourself (19–27 December)

This is your largest piece of work, and the one the agent should not do. TMLR expects ideas, claims and results to be
human-sourced.

| Section | Aim |
|---|---|
| Abstract | One question, one answer, at most five numbers |
| Introduction | Why anyone should care, what you found, what you don't claim |
| Section 6.2 | One table, one message. It now reports about 70 numbers |
| Discussion and conclusion | What a reader should do differently, then the limits |

- Keep the `{{< var Name >}}` entries for numbers. If you need a new one, ask and the agent adds it to the report.
- The agent may check facts, numbers and consistency, and point out unclear sentences. It should not draft these
  sections.
- Rewrite the AI-use footnote so that it describes what happened, the second plan included. Don't soften it.

## YOU-4: check proofs and citations (by 29 December)

- Work through each proof in Appendix A on paper. If you can't reproduce one, simplify the claim or cut it.
- Open every paper you cite for a specific finding and confirm the finding. Start with Que & Belkin (2016),
  Pękalska et al. (2006), Jurie & Triggs (2005) and Coates & Ng (2011).
- Send the agent anything that looks wrong.

## YOU-5: defence session (30 December)

The agent asks, you answer without notes, and it checks your answers against the paper. Be ready for at least these:

1. State the problem and the main result in two sentences.
2. What exactly differs between RTC and LTC, and what is held fixed?
3. Why a sign test? What does Holm's correction do here?
4. What does the Hodges–Lehmann estimate measure?
5. What were the held-out datasets held out from, and what had you already seen?
6. Why did you change the protocol, and which method gained most?
7. What does Proposition 4.2 say, and why are its constants not useful in practice?
8. Why does whitening make the result depend only on the span of the landmarks?
9. Why did the centre-law prediction fail?
10. Nyström beats your method. Why should anyone read this paper?

**Pass mark:** you can answer all ten, and say where in the paper each answer is. Anything you can't defend is
rewritten or cut, and then asked again.

## Stage 5: final build (agent, after YOU-5, about 10 minutes)

1. Run `make test`, `make lint`, `make report` and `make verify`, then render and rebuild the supplement.
2. Check that the PDF has no names or links to the repository, no `??`, the footnote on page 1, and "References"
   starting on page 12 or earlier.
3. Compare every number in the abstract and introduction with the tables.
4. Open a pull request. It merges only when you say so.

## YOU-6: submit (from 4 January)

1. Read the final PDF from start to finish once.
2. Check the [TMLR homepage](https://jmlr.org/tmlr/) and the [FAQ](https://jmlr.org/tmlr/faq.html) for changes to the
   dates or the AI rules.
3. Follow section 2 of `SUBMITTING.md`. Only you can do this: it needs your account, your conflicts of interest and
   your choice of Action Editors.
4. Upload `tmlr-submission.pdf` and `supplement.zip`.
5. Keep time free for the reviews. TMLR asks for replies within two weeks of the third one.

**Before you press submit:** a sole author who does not review for TMLR gets two submissions a year, and a desk
rejection uses one. If YOU-5 did not go well, wait.

## Not in this plan

- More datasets, beating Nyström, or new theory.
- Trimming the NeurIPS version (see `NEURIPS_PLAN.md`).
- The public site, the student guide and the long version of the paper. Update them after submission.
