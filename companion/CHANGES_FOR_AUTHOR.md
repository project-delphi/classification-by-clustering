# Changes to the student guide: for the author

## Five sittings and figures that move (branch `site/guide-interactive`, 2026-12-24)

### Please check these three

1. **The AI usage statement.** It said "The author checked it and takes full responsibility for it". It now says only
   "The author takes full responsibility for it", because nobody had checked the new text when it was written. Put
   "checked it and" back once you have read the guide.
2. **The open check in Lesson 2** (@sec-converge). The guide now says in public that some classification models may have
   stopped too early, that this touches 16 of the 22 held-out sets, and that the verdicts are provisional until the
   refit. The answer to the opening guess, the first planned comparison and the summary point to it.
3. **Four notes to you** are still in the source as `<!-- PENDING: ... -->` comments. They are older than this change.

### What changed

- **A main route of five sittings**, about an hour each: cells, tents, kernels, fair tests, evidence. Each one opens with
  what you will be able to do and closes with one question. A sitting can be read without the optional sections.
- **Optional sections are marked and folded.** Eighteen sections go deeper than the route needs. The web page
  shows their first line and a button; the PDF prints them whole.
- **Eight figures the reader can move** (web page only): the three-clustering staircase, the triangle code of a point,
  the slope between 3 and 4, a fit to a wave, one prediction by two routes, the poll of walls, an optimiser that stops
  early, and the planned comparisons with datasets left out. `site/assets/js/worked.js` holds their arithmetic, and the
  tests compare it with NumPy, scikit-learn and the project's own statistics.
- **A guess at the start**, which @sec-one-row answers.
- **Answers under the questions** on the web page, behind "Show the answer". The PDF keeps them in the last appendix.
- **One row of results taken apart** (@sec-one-row) before the table of five, so a reader who skips @sec-stats can still
  read a verdict.
- **New at the end:** the guide on one page, eight statements to judge true or false (F1 to F8), a transfer question
  about the kind of method (T5), and a project whose large first lead is gone after ten more seeds.
- **The pictures of the five views** now sit inside their boxes. The figure that shows all five stays in @sec-views.
- **PDF:** callouts no longer break at their first table, so there are no half-empty pages.

### Numbers and links

- Questions 22, 23 and 24 swapped places: old 24 is now 22, old 22 is 23 and old 23 is 24. Question 25 moved to
  @sec-planned. All other numbers are unchanged.
- Every anchor of the published guide still works.
- No result changed. Every result still comes from `_variables.yml`. The new figures compute theirs in the page.

## Earlier: the five disguises (PR #16)

> **Superseded names (PR #17, 2026-12-24).** These notes record the guide as PR #16 left it. The "disguises" are
> now called *views*: `fig_disguises` is `fig_views`, §6 is "One pipeline, five questions" (`@sec-views`), and
> questions D1–D4 are V1–V4.

Branch `site/guide-connections`, cut from `main` at `170bc19`. Local commits only: nothing pushed, no pull
request, GitHub Pages not republished. Written 2026-12-21 by a headless Claude Code job ("Job G").

## In one paragraph

Two reviewer agents (undergrad and pedagogy, `sonnet`) each listed their top 15 problems
(`companion/REVIEW_NOTES.md`). I fixed the problems both agreed on and most of the rest. I then added a
thread that ties the guide together, **"one idea, five disguises"**: a four-point running example that
returns in five boxes and in a new summary section (§6) with a table and a figure. The undergrad reviewer
re-read the changed parts and checked every number in the running example by hand. It found no arithmetic
errors, and I fixed the ten clarity and overclaiming points it raised. **No claim about results changed.**
Every result number still comes from `{{< var >}}`. The only typed numbers are the toy example's.

## Commits

| Commit | What |
|:--|:--|
| `ceb1c05` | `REVIEW_NOTES.md`: both reviews, and where they agree |
| `e053cac` | Step 2: the fixes both reviewers asked for, then the highest-ranked of the rest |
| `9701424` | Step 3: the five-disguises thread, `fig_disguises`, two references |
| `b67bcc8` | Step 4: fixes from the re-review |
| (last) | Two small pointers, and this file |

## What changed, and why

**Introduction (§1).** The learning goals named the Hodges–Lehmann estimate, Holm's correction and "ridge is a
kernel method" before any of them had been defined (both reviewers). The goals are now in plain words. A
four-line "recipe" (pick centres, describe points relative to them, glue, fit a linear model) comes first.
A paragraph announces the five-disguises thread, and the reading path "The core" now includes §6.

**Notation (undergrad #7).**
- The sigmoid is now written $\operatorname{sigmoid}$. Before, $\sigma$ meant both the sigmoid and the Gaussian width.
- The RFF offset is $\theta$. Before, it was $b$, the same letter as the intercept.
- The width multiplier in the median heuristic is $s$. Before, it was $m$, which also counts copies and landmarks.
- "One of $C$ classes" is now "one of a few classes", because $C$ is the inverse penalty.
- A note says that $k$ and $M$ are reused on purpose: centres per set, and sets glued together.
- The one-dimensional code example (§3.2) had a 2-cell $\pi_3$ where the setup had a 4-cell one. It now
  uses the setup's own three clusterings, with the point $x=0.3$.

**§3 Features.**
- One sentence explains what SCF-local's "slopes inside a cell" are: a cluster-gated linear term, checked
  against `estimators.py`.
- One sentence foreshadows that the bank is the project's starting point and "most of it is not needed"
  (undergrad #13).

**§4 Triangle codes (undergrad #11).**
- The guide now says why the cut is the point's own average distance: a yardstick each point carries with it.
- The garbled sentence about how far a tent reaches is rewritten.
- The pointer "this one needs a closer look" now says it comes after the optional box.

**§5 Kernels (both reviewers' top items).**
- The section opens with its three-step take-away.
- The representer step now says that the intercept is unpenalised.
- The claim "$a_i$ = residual / $\lambda$" gets its one-line derivation.
- The claim that $x=2$ "looks more like" $x=1$ is checked against code size. The normalised similarities
  are 0.90 and 0.77, so the conclusion stands.
- The @fig-kernel prompt now says which panels to compare. I checked the figure first.
- The proposition gets a two-sentence summary first.
- The parenthesis on block scaling ("the thing analysed is not the thing run") is reworded.
- The "centres, not draws" argument is now a collapsed optional box. Its factor of three is flagged as
  "the paper's bound, which we do not derive here".
- Whitening is defined in one sentence where it is first used (Nyström, @tbl-random), instead of only by
  a pointer (undergrad #5).

**§7 Centre law (both reviewers).**
- A short "why this section exists" paragraph names the question and the four steps.
- *Bump*, *price* and *share of centres near c* are now defined. The undergrad reviewer's main complaint
  was that a tent is broad, not a local bump.
- The quantisation exponent is explained in plain words, with $d=1$ and $d=2$ examples and the intuition
  of diminishing returns.
- H6 was mentioned but never defined. It is now stated, and the text says where it is tested.

**§8 Fair testing.**
- $\gamma$ is defined once, in words, and the old width grid is written out (undergrad #9).
- The convergence audit (path fits, final fits, the counts) is now a collapsed optional box, with a
  one-sentence summary that uses the existing variables `ConvNFits` and `ConvPathCapped` (both reviewers).
- A short "map of the tests" box now opens the statistics. It asks three plain questions; the first draft
  named the tools and was itself flagged as jargon.
- The Wilcoxon subsection now says up front that it is context and never changes a verdict.

**§9 Results.**
- A "how to read a row" paragraph sits under @tbl-planned.
- A sentence lists which methods of @tbl-methods the planned comparisons need.
- A toy (6 wins and 4 losses become 6 wins out of 7) shows why setting ties aside moved the sign-test $p$.
  The paragraph also explains what an exact tie is (undergrad #4).
- In §10, "Question 7 found…" now states the fact in the text.

## The five-disguises thread

**Running example.**
- Training points P1 = (0,0), P2 = (4,0), P3 = (7,12) and P4 = (9,0), with labels 1, 3, 8 and 4.
- Centres $\mu_1$ = (2,0), $\mu_2$ = (7,0) and $\mu_3$ = (9,12).
- I chose these by a small search because every one of the twelve point–centre distances is a whole number
  (from the 5-12-13 and 9-12-15 triangles), and every triangle code is a whole-number vector.
- P2 sits half a unit from a cell wall, so one-hot and triangle codes disagree there in an instructive way.
- The six random draws of two centres from the four points have no ties.

**Where the disguises appear.**

| Disguise | Where | In the example |
|:--|:--|:--|
| 1. Lookup table | §3.1 | cells, and the averages 2, 4 and 8; P1 and P2 cannot be told apart |
| 2. Voronoi cells and distances | §4.1 | the distance table and triangle codes; P2's code (4,3,0) "sees" the wall |
| 3. A kernel | §5.2 | the 4×4 triangle Gram matrix; P2–P4 is 0 one-hot but 15 triangle; the representer formula for f(P2) |
| 4. Monte Carlo | §5.4 | all six random draws listed, and the exact share kernel (5/6 … 0) |
| 5. A crowd (bagging) | §5.4 | three random draws against one draw repeated, with variance 2/9 against 2/27 |

Each box ends with "where this disguise stops fitting".

**Summary section, new §6 "One idea, five disguises".** It contains:
- @tbl-disguises: for each disguise, what the object is, the toy instance, what it makes obvious, and where
  it breaks;
- @fig-disguises;
- the chain from each disguise to the next, including the textbook formula for the variance of an
  average of correlated members, $(1+(M-1)\rho)/M$, which the paper already uses in its theory section;
- a "two lenses on repeated draws" paragraph (undergrad #6) that relates the crowd view to the price-list
  view and says plainly that the guide does not separate them;
- questions D1–D4, answered at the end of the answers section. They are lettered D, not numbered, so the
  existing questions 1–34 and every "Question N" reference keep their numbers.

**Figure.**
- `fig_disguises()` is new in `src/cbc/report.py` and is called from `report()` just after
  `fig_centre_law()`.
- It draws from the toy coordinates only (no results files, no fitting) and saves through `save()`.
- I did **not** run `make report`. I ran only this function, so `_variables.yml` and the other generated
  files are untouched.
- `make report` will reproduce the same three files: `paper/figures/fig_disguises.{pdf,png}` and
  `site/assets/img/fig_disguises.png`.

**References.** `breiman1996bagging` (Bagging predictors) and `galton1907vox` (Vox populi) are added to
`paper/refs.bib`. The paper does not cite them, so its bibliography is unchanged.

**Accuracy notes.**
- The bagging box says the read-out "may lean on some draws more than others". It cites the paper's own
  framing as stacked generalisation (`wolpert1992stacked`) rather than contradicting it.
- The variety story is labelled a hypothesis (H4 and H6) every time it appears.
- Nothing comes from the theory worktree. Everything in the thread is textbook material (Voronoi cells,
  kernels, Monte Carlo, bagging, correlated averages) or already in the guide.

## Checks

- `quarto render companion/index.qmd --to html` and `--to pdf` both succeed with no warnings and no
  unresolved cross-references. The PDF has 60 pages.
- I looked at the PDF pages with the new table and boxes. The draws table was transposed after it wrapped
  badly.
- `make lint` and `make test` pass: 104 tests.
- No experiments were run.

## What the reviewers raised that I did not fix

- **Restructuring big sections.**
  - Pedagogy #11 and undergrad #14: move most of @tbl-methods to an appendix.
  - Pedagogy #12: cut @sec-protocol to a before/after table.
  - Pedagogy #10 and undergrad #3: move the decision rule to the top of the statistics.

  I added signposts instead (the test map, "how to read a row", the list of the methods you need, the
  collapsed audit). Moving whole sections is a structural choice for you.
- **Pedagogy #15: collapse triangle-code properties 3 and 4.** Left in the main text, because later sections
  use them: property 3 in "the number of cells is not a width", property 4 in the mechanism appendix.
- **Undergrad #5: move the duplicate-landmark example from the Nyström appendix into §7.6.** I added a
  first-use definition of whitening instead. The appendix still holds the formula and the worked example.
- **Pedagogy #4: cut the hinge-loss/SVM aside in the representer paragraph.** Kept; it is one sentence, and
  the results table uses an SVM read-out.
- **Undergrad #12: the footnote saying an earlier version of the paper had the quantisation direction
  wrong.** Kept, because it looks like deliberate candour. Cut it if you agree that students don't need it.
- **Undergrad #7, partly.** $m$ still means both "copies" (§7.1) and "landmarks" (Nyström), and $k$ still
  appears in "$k$ nearest neighbours". Both are standard, and the roles are close.
- **Pedagogy #14 and the re-review: the `<!-- PENDING -->` comments.** All four are left. They are notes
  to you and do not render.

## For you to decide

1. **The H6 numbers in the mechanism appendix.** The guide used to mention bagged $k$-means without saying
   what it showed. The appendix bullet for panel (a) now quotes the paper's own exploratory result: bagged
   $k$-means is `MechBaggedOverLearned` points against restarts and `MechBaggedVsRandom` against random
   draws, the same sentence as `paper/sections/results.qmd`. This is the one place where I brought a
   result into the guide. Remove it if the guide should stay explanation-only there.
2. **Section numbering.** The new §6 pushes "The centre law" and every later numbered section up by one.
   Nothing outside the guide refers to its section numbers (I checked the site, paper and submission).
   Anchors (`#sec-…`) are unchanged.
3. **Names.** The toy uses P1–P4 and $\mu_1$–$\mu_3$. If you prefer letters, or $\boldsymbol p_i$ in maths,
   it is a search-and-replace in the guide plus the labels in `fig_disguises()`.
4. **Callout style.** The disguise boxes are `callout-note` (blue), like the optional boxes, which are
   collapsed. A distinct style would set the thread apart more clearly.
5. **The guide's date** (`date: 2026-12-12`) is unchanged.
6. **Site.** `save()` also wrote `site/assets/img/fig_disguises.png`. The microsite doesn't use it yet. It
   could go next to the random-partition explainer.
7. **Publishing.** Pages has not been republished. Merge and publish only when you are ready.
