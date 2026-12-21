# Review notes: student guide (`companion/index.qmd`)

Two reviews of the guide as it stood at commit `170bc19` (branch `site/guide-connections`), run on 2026-12-21
with the project's reviewer agents (`.claude/agents/`, model `sonnet`). Each was asked for its top 15
problems, ranked, with line numbers. Line numbers refer to that commit. The pedagogy reviewer read lines
1–1400 in full and only skimmed the rest; its items 11 and 12 rest on that thinner reading.

## Where the two reviewers agree

| Theme | Undergrad | Pedagogy | Plan |
|:--|:-:|:-:|:--|
| The kernel section (§4) packs too much in one place; the proposition on random triangle codes is a wall; the "centres, not draws" argument and the representer step are hand-waved | 2, 10 | 3, 4, 5 | State the take-away first; move the dependence argument into an optional box; justify the representer step and the residual claim in a line each; fix the "more like" comparison |
| The statistics come as a list of tools, and the rule that uses them comes last; the learning goals name tests before they are defined | 3 | 1, 10 | Preview the decision rule at the top of §6.6; mark which tools change the verdict and which are context; write the goals in plain words |
| The centre-law / price section: "price of a bump" and "share of centres near c" are never defined; the purpose arrives late; the quantisation exponent is cited, not explained | 1, 12 | 7 | Open with the question; define *bump*, *price* and *share near c*; explain the exponent in plain words |
| Ideas recur without the links being made: averaging, copies, bagging, Monte Carlo, the tape measure, "variety" | 6, 15 | 2, 6 | The "one idea, five disguises" thread (job step 3), plus a "two lenses, one fact" paragraph for variety |
| Lessons 1–2 and the protocol story drown the rule in audit numbers | 4, 8, 9 | 12, 13 | Put the convergence audit in a collapsed box; define $\gamma$ once; keep the rules and the toy examples |
| The results tables list ~20 methods and new metrics at once | 14 | 11 | Add a "how to read a row" line; leave the table (it is the paper's method list) |
| The triangle-code section: why subtract the average? properties 3–4 are a detour | 11 | 15 | Add the motivation; rewrite the garbled reach sentence; keep the properties (the guide's own examples use them) |
| The hypotheses H1–H6 are listed without where/how each is tested; H6 is undefined | 12 | 8 | Say where each is tested; define H6 in a phrase |

## Undergrad reviewer (final-year reader), top 15

1. **"Price of a bump" does not follow from the example (760–824).** A tent reaches over about half the data,
   so it is not a local bump; "share of centres near c" and "price of a bump near c" are never defined, so the
   lemma cannot be checked. *Fix:* a small numerical example; state the lemma as "roughly".
2. **The kernel proposition is a wall (650–731).** $Q$, the limit kernel, $\bar z_Q$, the $\sqrt{Mk}$ rescaling,
   bias versus noise and "three parts" in one go; "the real code divides each block by its largest value
   instead" says the thing analysed is not the thing run; "a fixed factor (three, in the paper's bound)" has no
   derivation. *Fix:* take-away first, dependence argument in an optional box.
3. **Statistics: too many tools, and the rule comes last (1145–1258).** Wilcoxon is taught in detail but
   "never changes the verdict"; the learning objective (107) names the tests before they are defined.
   *Fix:* open with the rule and a one-line preview of each tool; shrink Wilcoxon or mark it optional.
4. **The protocol-flip story is hard to follow (1468–1533).** How do exact ties arise between two different
   methods? "Wins unchanged, yet p fell" needs the arithmetic. *Fix:* a three-line toy table (9/4 becoming 9/0).
5. **Whitening is used long before it is defined (722, 824, 1281, 1653; defined at 882 and in the appendix).**
   *Fix:* move the duplicate-landmark example up to §5.6.
6. **Two explanations of "variety" are never reconciled (797–803, 1675–1699).** Averaging smooths only where
   partitions disagree (@tbl-walls); repeats make a bump cheap (@tbl-copies). Same mechanism or not?
   *Fix:* a "two lenses, one fact" paragraph: which is about noise, which about price, can the data tell them apart.
7. **Notation collisions.** $\sigma$ is the sigmoid and the Gaussian width; $b$ the intercept and the RFF
   offset; $m$ the number of copies, of landmarks and the width multiplier; $M$ counts clusterings and draws;
   $C$ the number of classes and the inverse penalty; the 1-D example (242) has a 4-cell $\pi_3$ but the code
   example (249) a 2-cell one. *Fix:* rename; make 249 match 242.
8. **The convergence lesson drowns in audit numbers (1047–1125).** "Path fits", "final fits" and the audit
   counts are student-hostile; the gradient explanation is hand-waved. *Fix:* keep the Nyström story and
   Rule 2; move the audit to an appendix.
9. **Grid-edge statistics and $\gamma$ (1004–1042).** A dozen percentages in one paragraph; "$\gamma=1/(2\sigma^2)$
   was ¼, 1 or 4 divided by $d$" cannot be read. *Fix:* define $\gamma$ once; fewer percentages.
10. **Kernel view: "which code? = which kernel?" (538–568).** The representer step skips the bias and the
    loss; "each $a_i$ is the residual divided by $\lambda$" is unproved; the example says $x=2$ is "more like"
    $x=1$ although triangle similarity grows with code size. *Fix:* compare normalised similarities.
11. **Why subtract the average distance? (316–364).** No motivation for $\bar z$ as the cut; the reach sentence
    (361–363) is garbled; "This one needs a closer look" (405) points past a collapsed box. *Fix:* one sentence
    of motivation; rewrite 361–363.
12. **Centre-law maths unexplained (836–916).** $q^{d/(d+2)}$, intrinsic dimension and the tenth-neighbour
    density arrive with citations only; the footnote on an earlier paper version is irrelevant to a student.
13. **The bank is name-dropping (262–279), then discarded.** *Fix:* foreshadow that the bank turns out not
    to be needed; one sentence on local slopes.
14. **Results tables and prose are dense (1284–1327, 1577–1599).** Twenty methods; "share of the gap closed"
    defined in one sentence; the winners paragraph carries about fifteen numbers.
15. **Concepts reappear without the link being made.** 1747 "Question 7 found…" hides a result in an answer;
    the tape measure returns at 683 and 2101 without a signpost; random partitions vs RTC never contrasted.

*Leave alone:* the triangle-code worked example and @tbl-tent, the one-wall example, the tape-measure
analogy, the grid-binding table, the sign/Holm/HL toy examples, the answers.

## Pedagogy reviewer (teaching expert), top 15

1. **The question and goals come before the vocabulary (81–94, 98–109).** Goals 3 and 5 are unreadable at
   that point. *Fix:* plain-word goals and a five-line preview of the pipeline; move the statistics goal.
2. **No map of how the ideas connect (whole guide).** Cells, distances, triangle codes, kernels, random
   landmarks and averaging appear as separate sections. *Fix:* a one-page "thread" figure or table; a
   one-line link at the start of each section; @tbl-random is the best linking device and is buried.
3. **§4 has too many new ideas in one place (509–749).** *Fix:* split into "kernel = shared-cell count",
   "averaging and Monte Carlo", "RTC's limit kernel"; mark 687–702 optional.
4. **The representer theorem is asserted by a hand-wave (538–556).** *Fix:* a two-point numeric example, or
   label the argument optional; cut or defer the hinge/SVM aside.
5. **The leap from "stacking averages kernels" to "the triangle code is a kernel" skips a step (641–666).**
   *Fix:* a worked check showing the code's dot product as an average over centres; say it is the same move
   as for one-hot cells, with tents in place of boxes.
6. **"Bagging" is never named, so the averaging thread is hidden (632–636, 797–803).** *Fix:* a callout
   linking averaging random partitions to bagging; @tbl-copies is the penalty-side view of the same stacking;
   say "stacking" here means concatenating codes, not stacked generalisation.
7. **§5 (the price argument) is long and its purpose unclear until late (751–880).** *Fix:* open with "why
   might random beat $k$-means?"; put the quantisation exponent and whitening table in optional callouts.
8. **H1–H6 listed with no stated payoff (904–933).** H6 undefined; the density estimator arrives at first
   mention. *Fix:* one sentence per hypothesis on what to look for and where it is tested.
9. **Figures explained after the fact (254, 297, 366, 613, 866).** *Fix:* a "look at panel X, notice Y"
   sentence before each; for @fig-kernel, compare the re-seeded $k$-means panel with the random ones.
10. **Five statistical tests in one sitting (1146–1258).** *Fix:* promote the decision rule to the top;
    mark Wilcoxon, random effects and Friedman optional.
11. **@sec-results: many method names and metrics at once (1276–1420).** *Fix:* lead with the five
    planned methods; a "how to read a row" example under @tbl-planned.
12. **@sec-protocol is a long narrative (1467–1566).** *Fix:* a before/after table and one paragraph.
13. **The lessons are over-detailed for a first read (1004–1042, 1047–1121).** *Fix:* one toy example and
    one rule each; move the audit accounting to an appendix.
14. **A pending editor comment is left in the source (1141).** *Fix:* resolve the wording and delete it.
15. **Five triangle-code properties with a mean/median/MAD detour (321–331, 383–405).** *Fix:* keep
    continuity, boundedness and scale in the main text; collapse properties 3 and 4 and the exploratory check.

*Keep:* the 0/3/6/9 example and @tbl-tent, the one-wall example and @tbl-walls, the tape-measure and
repeated-student example, the twin example, @tbl-grid, the sign/Wilcoxon/Holm examples, the question boxes.

## Triage

Fixed first: the agreed themes above, then notation (U7), whitening-before-definition (U5), the figure prompts
(P9), the bank foreshadow (U13). What was done, and what was left for the author, is in
`companion/CHANGES_FOR_AUTHOR.md`.
