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
  - "tests/test_guide.py"
  - "tests/test_guide_js.py"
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
  - `companion/`, the student guide: a main route of five sittings of about an hour each. Everything the route does
    not need is optional and marked so.
- **How the guide is built.** One source, `companion/index.qmd`, makes the web page and the PDF. The page must read well
  without JavaScript, and the PDF must stand on its own.
  - `## Heading {#sec-x .extra gist="What it adds."}` marks an optional section. `guide.lua` prints the gist under the
    heading in both formats, and `guide.js` folds the section on the page. Nothing on the main route may depend on one.
  - `::: {#sitting-N .sitting}` and `::: {.sitting-end}` open and close a sitting. The closing question carries its answer as
    `[...]{.reveal}`: a "Check" button on the page, a footnote in the PDF.
  - Questions are numbered through the whole guide (1, 2, ..., then V, T and F), and `sec-answers` answers them by the
    same numbers. `guide.js` copies each answer under its question, and the page's header makes MathJax wait for the
    copies. In a chapter's question box, `#questions-<chapter>`,
    those that need an optional section come last, after "*After the optional section(s):*".
  - `::: {#live-x .live}` holds a figure that the reader can move: its title, a `.live-stage` that `figures.js` fills, a
    `.live-try` list, and what the reader should see. Leave it out of the PDF with `content-visible`. Its numbers come
    from `worked.js`, and a claim about it in the text needs a test in `tests/test_guide_js.py`.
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
  `tests/test_mini_js.py` runs `mini.js` under node against NumPy, scikit-learn and `cbc.stats`. `tests/test_guide.py`
  holds the guide's worked examples, questions and code to the numbers it prints, and `tests/test_guide_js.py` does the
  same for its moving figures.
- **Screen sizes.** The site targets laptop and desktop screens only, about 1024px wide and up. Check the layout at
  1024–1440px and on a wide monitor, in light and dark. Don't spend effort on phone layouts.
- **Code and styling** (`site/assets/`).
  - The palette is defined at the top of `css/site.css`.
  - `core.js`: menu, section bar, tooltips, data loading. `home.js`, `tour.js`, `evidence.js`: one per page.
  - `mini.js`: the method in plain JavaScript, for figures that compute as the reader drags. No DOM in it.
  - The guide's page: `guide.js` (folding, answers, the guess, the list of sittings), `figures.js` (the moving figures)
    and `worked.js` (their arithmetic, no DOM). Their styles are in `companion/guide.scss`.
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
