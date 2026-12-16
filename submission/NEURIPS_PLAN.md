# NeurIPS version: deferred, with a plan

**Decision (16 December 2026).** TMLR is the submission target. The NeurIPS build is later work, for a separate
session, aimed at NeurIPS 2027 (deadline expected mid-May 2027; the 2026 deadline has passed). Until then the
NeurIPS PDF must keep compiling, but nobody should trim it during TMLR work. TMLR and NeurIPS do not allow
simultaneous review (see `SUBMITTING.md`).

## Where things stand

- **Length.** `neurips-submission.pdf` has about 12 content pages against a limit of 9: the main text ends at the top
  of page 13, where "References" starts. That means cutting a little over 3 pages. The check in `SUBMITTING.md` wants
  "References" on page 10 or earlier.
- **This is not new.** At commit 3ef7751 (before the final v6 write-up) "References" was already on page 12. The v6
  additions (held-out family, foundation models, the centre-law test) added about a page.
- **Shared text.** Both venues build from `submission/sections/*.qmd`. TMLR has no page limit, so cuts for NeurIPS
  must not shorten the TMLR text.
- **Page map** (start page of each section in the NeurIPS PDF, 16 December 2026):

  | Section | Starts | Approx. length |
  |---|---|---|
  | Introduction | 1 | 1.3 |
  | Related work | 2 | 1.0 |
  | Codes around centres (method) | 3 | 0.8 |
  | What a linear read-out on codes computes (theory) | 4 | 2.0 |
  | Experimental protocol | 6 | 1.2 |
  | Results: benchmark | 7 | 1.0 |
  | Random versus learned centres | 8 | 1.0 |
  | Why do random centres work? | 9 | 1.2 |
  | Where the centres come from, and how they are coded | 10 | 1.0 |
  | Testing the centre law | 11 | 0.5 |
  | Many targets, one fit | 11 | 0.7 |
  | Which partitions matter? | 12 | 0.4 |
  | Discussion and conclusion | 12 | 0.6 |

- **Other open NeurIPS items.**
  - Replace `neurips_2026.sty` with the 2027 kit and update `\usepackage{neurips_2026}` in `neurips_layout.tex`.
  - Re-answer `checklist.tex` against the final text. Item 7 was rewritten in v6.
  - Rebuild `supplement.zip` with `scripts/make_supplement.py`.

## Plan

1. **Use one text with a NeurIPS switch.** `journal.qmd` already sets `public-version: true`, and the sections use
   `content-visible`/`content-hidden when-meta="public-version"`.
   - Add `venue-neurips: true` to `neurips.qmd`.
   - Wrap passages that NeurIPS drops in `::: {.content-hidden when-meta="venue-neurips"}`.
   - Write short NeurIPS replacements inside `::: {.content-visible when-meta="venue-neurips"}`.
   - Put the full moved material in a NeurIPS-only appendix file, for example `sections/neurips_moved.qmd`, included
     from `neurips.qmd` after `\appendix`, so nothing is lost.
   - Check first that `when-meta` works for a block div and a boolean key, the way it already does for inline spans.
2. **Cut in this order, largest first.** Estimates come from the page map above, about 4 pages in all; at least 3.1
   are needed.
   - **Centres and codes.** Move "Where the centres come from, and how they are coded" (`tbl-landmarks` and its text)
     to the appendix and leave three sentences: centres need the data's location and spread, the activation and the
     whitening both matter, and the cost of learned centres belongs to unwhitened codes. About 0.8 pages.
   - **Many targets.** Move "Many targets, one fit" and `fig-multitask` to the appendix and leave two sentences. About
     0.6 pages.
   - **Theory.** Keep the statements of the propositions and the lemma. Move the commentary that follows Prop. 2 and
     the centre-law exposition to the appendix. About 0.7 pages.
   - **Related work.** Compress to about half a page. About 0.5 pages.
   - **Partitions.** Leave a one-sentence pointer for "Which partitions matter?" and move the rest. About 0.3 pages.
   - **Protocol.** Shorten the dataset caveats and the grid paragraph, and move the detail to `sec-app-data`.
     About 0.4 pages.
   - **Figures.** Drop `fig-planned` from the main text, since `tbl-planned` carries the result. Shrink `fig-cd`.
     About 0.3 pages.
3. **Keep in the main text.** These carry the reporting commitments in `reviews/analysis_plan.md`:
   - the held-out family (`tbl-planned`, sign test first), with RTC against LTC stated by the decision rule;
   - RTC against Nyström as measured, including that its significance does not survive dropping Dow Jones and
     airline delays;
   - the centre-law test summary (H1 has little support, H2 holds);
   - the 8-dataset studies labelled exploratory;
   - the foundation-model context sentence and the limitations.
4. **Verify.**
   - `cd submission && quarto render`. There must be no warnings and no `??`.
   - `pdftotext -f 10 -l 10 neurips-submission.pdf - | grep -n References` must find it on page 10 or earlier.
   - The TMLR text must be unchanged: diff `pdftotext tmlr-submission.pdf` before and after; the result should be
     empty apart from dates.
   - Run `scripts/make_supplement.py` for the anonymity check.

## Do not

- Do not change numbers by hand. Every number stays a `{{< var >}}` or a generated table.
- Do not change the analysis, the family or the decision rule to save space.
- Do not shorten the TMLR or journal text as a side effect.
