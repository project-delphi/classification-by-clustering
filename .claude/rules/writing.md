---
paths:
  - "paper/**"
  - "submission/**"
  - "companion/**"
  - "_quarto.yml"
---

# Writing: paper, submission and student guide (Quarto)

- **Numbers.** Every result comes from `{{< var Name >}}` (`_variables.yml`) or an included table from
  `paper/tables/`. If a claim needs a number that doesn't exist yet, add it in `src/cbc/report.py`.
- **Paper PDF.** `paper/stacked-clustering.pdf` is a two-column `article` built with pdflatex and newtx. It must
  stay within **12 pages excluding references**. Check with `pdfinfo` after `make paper`. Include paths are relative
  to `paper/index.qmd`.
- **Submission.** `submission/` is its own Quarto project. It links to `../_variables.yml`, the figures, the tables
  and `refs.bib`. Render it with `cd submission && quarto render`.
  - `neurips.qmd` and `tmlr.qmd` are the anonymous versions. They share `submission/sections/*.qmd`, a condensed
    rewrite of the paper, and reuse `paper/sections/appendix.qmd`.
  - When a claim changes in `paper/sections`, update `submission/sections` too.
  - `journal.qmd` builds the same text non-anonymously in TMLR's preprint style, as
    `stacked-clustering-journal.pdf`. `make paper` copies that PDF into `paper/`, and the site links to it.
  - The official `neurips_2026.sty` and `tmlr.sty` are used when they are present. Otherwise `*_layout.tex`
    emulates the page geometry.
  - `scripts/make_supplement.py` builds the anonymous code archive. It refuses to zip if any identifying string
    remains.
- **NeurIPS status.** The 9-page limit covers the main text only. TMLR is the current target, and the NeurIPS build
  is about 12 pages. Trimming it waits for a separate session that follows `submission/NEURIPS_PLAN.md`. Keep it
  compiling, but don't trim it during TMLR work.
- **Student guide.** `companion/index.qmd` reuses `paper/figures` and `_variables.yml`. It is written for a
  final-year undergraduate. `site.md` explains its sittings, optional sections, questions and moving figures. After a
  change, look at the PDF as well as the page: `guide.lua` treats the two formats differently. The PDF header in
  `index.qmd` patches `longtable`, because an unpatched one breaks a callout at its first table and leaves the page empty.
- **Pandoc gotchas in `.qmd`.** Don't put a digit right after a closing `$`. Don't use `~`, which pandoc reads as
  subscript.
- **Build needs.** `make paper` needs Quarto with TinyTeX (`quarto install tinytex`), and network access on its first
  run.
