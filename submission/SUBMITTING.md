# How to submit

Two anonymous versions are built from one text in `submission/sections/`:

| File | Venue | Limit |
|---|---|---|
| `tmlr-submission.pdf` | TMLR (rolling, but closed for the December break: **reopens 4 January 2027**, see jmlr.org/tmlr) | no page limit, but keep the main text (before the references) within **12 pages**: reviewers then get 2 weeks instead of 4 |
| `neurips-submission.pdf` | NeurIPS main track | 9 content pages; references, appendix and checklist extra. **Currently about 12: deferred, see `NEURIPS_PLAN.md`** |
| `supplement.zip` | either | anonymous code, raw results of both protocols, analysis plan (about 10 MB; TMLR allows 100 MB) |

The public paper (`paper/`) and the site keep the author's name and links; never upload them to a double-blind venue.

## 1. Rebuild everything

```sh
PYTHONHASHSEED=0 uv run cbc report --config configs/full.yaml   # numbers, tables, figures
cd submission && quarto render && cd ..                           # both PDFs
uv run python scripts/make_supplement.py                          # supplement.zip; fails if it finds a name or URL
```

Then check by eye: open both PDFs, confirm the footnote on AI assistance is on page 1 of the TMLR PDF, "Anonymous Author(s)", no URLs or names, references resolve (no `??`),
and for NeurIPS that "References" starts on page 10 or earlier (`pdftotext -f 10 -l 10 neurips-submission.pdf -`).

## 2. TMLR (recommended first)

1. Create or update an OpenReview profile (openreview.net) for every author.
2. Read the author guide and editorial policies (jmlr.org/tmlr/author-guide.html,
   jmlr.org/tmlr/editorial-policies.html). Key rules: double-blind; the unmodified `tmlr.sty`/`tmlr.bst` (this
   build uses them, anonymous by default); the work must not be under review elsewhere at the same time.
3. **AI assistance.** TMLR requires it to be disclosed in a footnote on the first page. The footnote is in
   `sections/introduction.qmd` and the longer statement in `sections/statement.qmd`. Read both and change them if they do not
   describe what happened. TMLR's FAQ also expects the ideas, claims and results to come from the human authors, and says
   papers largely written by a language model will be examined closely. Before submitting, check every claim, proof and
   citation yourself, and be ready to defend them without help.
4. On OpenReview, open the TMLR venue and choose "Submit". Fill in title, abstract (from `submission/front.yml`, with the
   `{{< var … >}}` values filled in: copy it from the PDF), and authors. The author list cannot change later. Upload
   `tmlr-submission.pdf`, and `supplement.zip` as supplementary material.
5. The form also asks for competing interests, funding, human subjects (none: public data only), suggested Action Editors, and
   the submission length (12 pages or fewer). Pick two or three Action Editors who work on kernel methods, random features or tabular
   learning.
6. A public preprint (arXiv, or the existing site) is allowed, but do not link it from the submission.

## 3. NeurIPS (next cycle)

Deferred (16 December 2026): the NeurIPS PDF is over its page limit. `NEURIPS_PLAN.md` has the facts and the plan
for cutting it, for a later session.

The NeurIPS 2026 deadline (May 2026) has passed. For NeurIPS 2027 (deadline expected mid-May 2027):

1. When the 2027 call is out (neurips.cc), download the 2027 style kit and replace `neurips_2026.sty` and
   `checklist.tex` (re-fill the answers from the current file); change `\usepackage{neurips_2026}` in
   `neurips_layout.tex`.
2. Register the abstract on OpenReview by the abstract deadline, then upload `neurips-submission.pdf` and
   `supplement.zip` by the paper deadline.
3. TMLR and NeurIPS do not allow simultaneous review: submit to one at a time. A TMLR rejection with reviews can be
   revised and sent to NeurIPS (or the reverse).
