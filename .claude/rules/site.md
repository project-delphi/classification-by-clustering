---
paths:
  - "index.qmd"
  - "tour/**"
  - "evidence/**"
  - "site/**"
  - "companion/**"
  - "_quarto.yml"
  - "tests/test_site.py"
  - "tests/test_mini_js.py"
---

# Website and student guide

- **Audience.** The reader is a final-year undergraduate. After changing text for them (`index.qmd`, `tour/`,
  `evidence/`, the text inside `site/assets/js/`, `companion/`), run the two reviewer agents in `.claude/agents/` on
  the change: `undergrad-reviewer` and `pedagogy-reviewer`.
- **What each page is for.**
  - `index.qmd`, the front page: the question, the answer, where to go. Keep it short. A newcomer should know within
    one screen what this is and which link is for them.
  - `tour/`: seven interactive stops that build the method.
  - `evidence/`: the planned comparisons first, then every result.
- **One menu.** `site/partials/_nav.qmd` serves those three pages and `_quarto.yml` serves the guide, the papers and
  the API page. Both must offer the same entries in the same order; `paper.scss` makes them look alike. The test
  suite compares them.
- **Numbers.** Keep every number data-driven:
  - In static text (`index.qmd`, `evidence/`, the guide), numbers come from `{{< var >}}`. That works inside
    `{=html}` blocks too.
  - In charts and in the text drawn by a script, they come from `site/data/*.json`, read with `getJSON`.
  - A verdict in words ("Random is better") carries `data-verdict="..."`, and the tests compare it with the generated
    verdict. If a rerun flips one, rewrite the sentence.
- **Tests.** `tests/test_site.py` checks menus, section bars, links between pages, saved links into the old one-page
  site, verdicts, the worked example, sharing metadata and the install lines. It also runs the quick start.
  `tests/test_mini_js.py` runs `mini.js` under node against NumPy, scikit-learn and `cbc.stats`.
- **Screen sizes.** The site targets laptop and desktop screens only, about 1024px wide and up. Check the layout at
  1024–1440px and on a wide monitor, in light and dark. Don't spend effort on phone layouts.
- **Code and styling** (`site/assets/`).
  - The palette is defined at the top of `css/site.css`.
  - `core.js`: menu, section bar, tooltips, data loading. `home.js`, `tour.js`, `evidence.js`: one per page.
  - `mini.js`: the method in plain JavaScript, for figures that compute as the reader drags. No DOM in it.
  - `forest.js`: the dot strips of the planned comparisons. `facts.js`: sentences built from the results.
  - `explainers.js` holds the three.js scenes and `common.js` their helpers. three.js r170 is vendored.
  - The pages use ES modules, so open them through `make serve`, not `file://`.
- **Quarto settings and traps in the hand-written pages.**
  - `minimal: true` keeps the page's own CSS and menu.
  - `html-table-processing: none` stops Quarto from parsing the HTML tables in the raw block. Without it, Quarto
    silently drops most of the page.
  - Use `<div id="main" role="main">`, not `<main>`: Quarto moves the first `<h1>` of a `<main>` into its own title
    block.
  - Write links from the root (`/tour/`, `/site/assets/...`). Quarto turns them into relative ones.
