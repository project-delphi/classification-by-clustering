---
paths:
  - "index.qmd"
  - "site/**"
  - "companion/**"
  - "tests/test_site.py"
---

# Microsite and student guide

- **Audience.** The reader is a final-year undergraduate. After changing text for them (`index.qmd`,
  `site/assets/js/site.js`, `companion/`), run the two reviewer agents in `.claude/agents/` on the change:
  `undergrad-reviewer` and `pedagogy-reviewer`.
- **Numbers.** Keep every number data-driven:
  - On the site, numbers come from `site/data/*.json`, read in `site.js`. `site.js` also holds the dynamic text:
    labels, captions, card text and findings.
  - In the guide, numbers come from `{{< var >}}`.

  `tests/test_site.py` checks the static shell. It looks for nav links and anchors, section numbering, neutral
  fallbacks for counts, absolute URLs in sharing metadata, and an install line that doesn't promise PyPI.
- **Screen sizes.** The site targets laptop and desktop screens only, about 1024px wide and up. Check the layout at
  1024–1440px and on a wide monitor. Don't spend effort on phone layouts.
- **Code and styling.**
  - The palette is defined at the top of `site/assets/css/site.css`.
  - `site.js` draws the results, `explainers.js` the interactive three.js scenes, and `common.js` holds shared
    helpers. three.js r170 is vendored.
  - The site uses ES modules, so open it through `make serve`, not `file://`.
- **Keep both `index.qmd` settings.**
  - `minimal: true` keeps the microsite's own CSS and nav. The Quarto theme is set only in `paper/index.qmd`.
  - `html-table-processing: none` stops Quarto from parsing the HTML tables in the raw block. Without it, Quarto
    silently drops most of the page.
