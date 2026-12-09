# How to submit

Two anonymous versions are built from one text in `submission/sections/`:

| File | Venue | Limit |
|---|---|---|
| `tmlr-submission.pdf` | TMLR (rolling, any time) | no page limit; main text about 8 pages |
| `neurips-submission.pdf` | NeurIPS main track | 9 content pages; references, appendix and checklist extra |
| `supplement.zip` | either | anonymous code + raw results (about 2 MB) |

The public paper (`paper/`) and the site keep the author's name and links; never upload them to a double-blind venue.

## 1. Rebuild everything

```sh
PYTHONHASHSEED=0 uv run cbc report --config configs/full.yaml   # numbers, tables, figures
cd submission && quarto render && cd ..                           # both PDFs
uv run python scripts/make_supplement.py                          # supplement.zip; fails if it finds a name or URL
```

Then check by eye: open both PDFs, confirm "Anonymous Author(s)", no URLs or names, references resolve (no `??`),
and for NeurIPS that "References" starts on page 10 or earlier (`pdftotext -f 10 -l 10 neurips-submission.pdf -`).

## 2. TMLR (recommended first)

1. Create or update an OpenReview profile (openreview.net) for every author.
2. Read the author guide and editorial policies (jmlr.org/tmlr/author-guide.html,
   jmlr.org/tmlr/editorial-policies.html). Key rules: double-blind; the unmodified `tmlr.sty`/`tmlr.bst` (this
   build uses them, anonymous by default); the work must not be under review elsewhere at the same time.
3. On OpenReview, open the TMLR venue and choose "Submit". Fill in title, abstract (from `submission/front.yml`),
   authors, and upload `tmlr-submission.pdf`. Upload `supplement.zip` as supplementary material.
4. After submitting you will be emailed to suggest Action Editors: pick two or three who work on kernel methods,
   random features or tabular learning.
5. A public preprint (arXiv, or the existing site) is allowed, but do not link it from the submission.

## 3. NeurIPS (next cycle)

The NeurIPS 2026 deadline (May 2026) has passed. For NeurIPS 2027 (deadline expected mid-May 2027):

1. When the 2027 call is out (neurips.cc), download the 2027 style kit and replace `neurips_2026.sty` and
   `checklist.tex` (re-fill the answers from the current file); change `\usepackage{neurips_2026}` in
   `neurips_layout.tex`.
2. Register the abstract on OpenReview by the abstract deadline, then upload `neurips-submission.pdf` and
   `supplement.zip` by the paper deadline.
3. TMLR and NeurIPS do not allow simultaneous review: submit to one at a time. A TMLR rejection with reviews can be
   revised and sent to NeurIPS (or the reverse).
