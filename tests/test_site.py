"""Static checks on the hand-written pages: the front page, the tour and the evidence page.

The moving parts are JavaScript, but what a reader loses first is static: a section the bar does not list, a link into
another page whose target has moved, a menu that changes from page to page, a verdict in words that a rerun has
overturned, or an install line that names the wrong package. Keep those honest here.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import numpy as np
import pytest
import yaml

from cbc.encoders import triangle

ROOT = Path(__file__).resolve().parents[1]
JS = ROOT / "site" / "assets" / "js"
BLOG = ROOT / "blog"
SOURCES = {"/": "index.qmd", "/tour/": "tour/index.qmd", "/evidence/": "evidence/index.qmd",
           "/companion/": "companion/index.qmd", "/paper/": "paper/index.qmd", "/api/": "api/index.qmd",
           "/blog/": "blog/index.qmd"}
SOURCES.update({f"/blog/{p.stem}.html": f"blog/{p.name}" for p in BLOG.glob("*.qmd") if p.stem != "index"})
OURS = ["/", "/tour/", "/evidence/"]
NAV, FOOTER = ((ROOT / "site" / "partials" / f"_{n}.qmd").read_text() for n in ("nav", "footer"))
PAGE = {url: (ROOT / src).read_text() for url, src in SOURCES.items()}
VARS = yaml.safe_load((ROOT / "_variables.yml").read_text())
QUARTO = yaml.safe_load((ROOT / "_quarto.yml").read_text())


def _ids(url: str) -> set[str]:
    text = PAGE[url]
    if url == "/paper/":
        text += "".join(p.read_text() for p in (ROOT / "paper" / "sections").glob("*.qmd"))
    return set(re.findall(r'\bid="([^"]+)"', text)) | set(re.findall(r"\{#([\w-]+)", text))


# ---------------------------------------------------------------------------------------------- navigation
@pytest.mark.parametrize("url", ["/tour/", "/evidence/"])
def test_the_section_bar_lists_every_section_in_order(url):
    bar = re.search(r'<nav class="secnav".*?</nav>', PAGE[url], re.S).group(0)
    links = re.findall(r'<a href="#([\w-]+)">(\d+)\. ', bar)
    assert [i for i, _ in links] == re.findall(r'<section[^>]*\bid="([^"]+)"', PAGE[url])
    numbers = [int(n) for n in re.findall(r'<p class="kicker">(\d+) ·', PAGE[url])]
    assert numbers == [int(n) for _, n in links] == list(range(1, len(links) + 1))


def _where(href: str) -> str:
    """The two ways of writing one address: /tour/ in a hand-written page, tour/index.qmd in _quarto.yml."""
    return "/" + re.sub(r"(^|/)index\.(html|qmd)$", r"\1", href.removeprefix("/")) if "://" not in href else href


def test_shared_navigation_styles_title_and_paper_descriptions():
    shared = QUARTO["format"]["html"]["css"]
    assert (ROOT / shared).is_file()
    navbar = QUARTO["website"]["navbar"]
    assert navbar["pinned"]
    assert f'<span>{navbar["title"]}</span>' in NAV
    details = re.findall(r"<span>(.*?)</span>", NAV[NAV.index('class="droplist"'):])
    papers = next(entry["menu"] for entry in navbar["left"] if entry["text"] == "Papers")
    assert len(details) == len(papers)
    for detail, item in zip(details, papers):
        assert f"[{detail}]{{.detail}}" in item["text"]


def test_both_menus_offer_the_same_pages_in_the_same_order():
    top = NAV[NAV.index('id="menu"'):]
    ours = [(_where(h), re.sub(r"<span>.*?</span>|<.*?>", "", t)) for h, t in re.findall(r'<a[^>]* ?href="([^"]+)">(.*?)</a>', top)]
    quarto = [(_where(i["href"]), i["text"]) for e in QUARTO["website"]["navbar"]["left"] for i in e.get("menu", [e])]
    assert [h for h, _ in ours] == [h for h, _ in quarto]
    for (_, a), (_, b) in zip(ours, quarto):  # Quarto's entries may add a few words
        assert b.startswith(a), (a, b)


def test_blog_index_and_cross_links():
    assert "blog/*.qmd" in QUARTO["project"]["render"]
    assert 'href="/blog/"' in NAV and 'href="/blog/"' in FOOTER
    assert 'href="/blog/"' in PAGE["/"].split("</header>", 1)[0]
    assert any(_where(link["href"]) == "/blog/" for link in QUARTO["website"]["page-footer"]["left"])
    posts = set(BLOG.glob("*.qmd")) - {BLOG / "index.qmd"}
    assert posts and posts == {BLOG / name for name in re.findall(r"\]\(([\w-]+\.qmd)\)", PAGE["/blog/"])}
    for post in posts:
        body = post.read_text()
        assert "](index.qmd)" in body, post
        for link in re.findall(r"\]\(([\w./-]+\.qmd)(?:#[\w-]+)?\)", body):
            assert (BLOG / link).is_file(), (post, link)
        used = set(re.findall(r"{{< var (\w+) >}}", body))
        assert used <= VARS.keys(), (post, used - VARS.keys())


def test_links_between_the_pages_have_a_target():
    pdfs = {"/paper/stacked-clustering-journal.pdf", "/paper/stacked-clustering.pdf",
            "/companion/stacked-clustering-student-guide.pdf"}
    for name in ("companion", "paper"):  # the PDFs that Quarto builds carry the name their front matter gives them
        assert any(p.startswith(f"/{name}/") and Path(p).name in PAGE[f"/{name}/"] for p in pdfs)
    for url in OURS:
        for href in re.findall(r'href="([/#][^"]*)"', PAGE[url] + NAV + FOOTER):
            path, _, anchor = href.partition("#")
            path = _where(path) if path else url
            if path in pdfs or path.startswith("/site/"):
                continue
            assert path in SOURCES, f"{url}: no page at {href}"
            assert not anchor or anchor in _ids(path), f"{url}: no target for {href}"


def test_saved_links_into_the_old_one_page_site_still_work():
    home = (JS / "home.js").read_text()
    moved = {p: set(re.findall(r'"([\w-]+)"', ids)) for p, ids in re.findall(r"(\w+): \[(.*?)\]", re.search(r"const MOVED = \{(.*?)\};", home).group(1))}
    assert set(moved) == {"tour", "evidence"}
    for page, ids in moved.items():
        assert ids <= _ids(f"/{page}/")
    old = "idea codes tower probe families kernel works triangle twocodes nystrom results who realdata business large knobs findings use read"
    for anchor in old.split():  # every heading that could be linked to on the one-page site
        assert anchor in moved["tour"] | moved["evidence"] | _ids("/") or anchor == "read" and 'location.replace("#start")' in home, anchor
    assert "start" in _ids("/")


def test_scripts_import_only_what_exists():
    files = {p.name: p.read_text() for p in JS.glob("*.js")}
    exports = {n: set(re.findall(r"^export (?:async )?(?:function|const) ([\w$]+)", t, re.M)) for n, t in files.items()}
    for name, text in files.items():
        for names, src in re.findall(r'^import \{([^}]+)\} from "\./([\w.]+)";', text, re.M):
            missing = {n.strip() for n in names.split(",")} - exports[src]
            assert not missing, f"{name} imports {missing} from {src}"
    for url in OURS:
        for src in re.findall(r'<script type="module" src="/site/assets/js/([\w.]+)"', PAGE[url]):
            assert src in files, f"{url} loads {src}"


# ---------------------------------------------------------------------------------------------- claims
IN_WORDS = {"Random is better": "RTC better", "Nyström is better": "Nyström better", "No difference shown": "no difference shown"}


def test_worded_verdicts_match_the_generated_ones():
    """If a rerun changes a verdict this fails: rewrite the sentence, and what the page concludes from it."""
    rows = {url: re.findall(r'<b data-verdict="(\w+)">(.*?)</b>', PAGE[url]) for url in ("/", "/evidence/")}
    assert len(rows["/"]) == 3 and len(rows["/evidence/"]) == 5
    for key, words in rows["/"] + rows["/evidence/"]:
        assert VARS[key + "Verdict"] == IN_WORDS[words], key


def test_the_answer_on_the_front_page_is_the_answer():
    answer = re.search(r'<p class="answer">(.*?)</p>', PAGE["/"], re.S).group(1)
    assert "It doesn't." in answer and "The gain is small" in answer
    assert VARS["HoRscLTwoVsKmtriLTwoVerdict"] == "RTC better"
    assert 0 < float(VARS["HoRscLTwoVsKmtriLTwoHL"]) < 1  # points
    assert VARS["NExploration"] == "8" and all("Eight datasets were used to develop" in PAGE[u] for u in ("/", "/evidence/"))


def test_the_notes_under_the_planned_comparisons_describe_them():
    text = PAGE["/evidence/"]
    assert "This verdict is new." in text and VARS["NarRscLTwoVsKmtriLTwoVerdict"] == "no difference shown"
    assert "Its interval lies just to the right of zero" in text and "Our limit is 0.05." in text
    row = "HoRscLocalLTwoVsScfLocalLTwo"
    assert 0 < float(VARS[row + "HLLo"]) < 0.1 and float(VARS[row + "SignP"]) >= float(VARS[row + "SignPRaw"]) > 0.05
    row = "HoLinearPcaLTwoVsLinearLTwo"
    assert float(VARS[row + "SignPRaw"]) < 0.05 < float(VARS[row + "SignP"])


def test_the_caveats_on_the_front_page_match_the_studies():
    text = PAGE["/"]
    assert "the two came out level" in text and VARS["PhMOneWL"] == "4/0/4"
    assert VARS["PhKEightLosses"] == "7" and VARS["NPhDatasets"] == "8"  # k-means ahead with 8 centres in all
    assert "But they never came top." in text and VARS["WinsKindRandomTriangleCodes"] == "0"
    named = sum(int(VARS["WinsKind" + k]) for k in ("FoundationModel", "NeuralNetwork", "Trees", "Linear", "Kernel"))
    assert "to a linear or kernel model on the rest" in text and named == int(VARS["NDatasets"])
    assert "if {{< var HoRscLTwoVsNystromLTwoFlips >}} dataset changed sides" in text and VARS["HoRscLTwoVsNystromLTwoFlips"] == "1"


def test_the_worked_example_adds_up():
    text = PAGE["/"][PAGE["/"].index('id="how"'):]
    dist = np.array([[2.0, 3.0, 13.0]])
    assert dist.mean() == 6 and triangle(dist).tolist() == [[4, 3, 0]]
    assert "The distances 2, 3 and 13 average 6, so the scores are 4, 3 and 0." in text
    terms = re.findall(r"<b>(\d)</b> × ([\d.]+)</span><span>([\d.]+)</span>", text)
    assert [float(s) for s, _, _ in terms] == [4, 3, 0]
    assert [float(s) * float(w) for s, w, _ in terms] == [float(p) for *_, p in terms] == [2, 4.5, 0]
    assert "<span>−3.5</span>" in text and '<span class="tot">3</span>' in text and 2 + 4.5 + 0 - 3.5 == 3


def test_triangle_rule_distinguishes_the_score_and_its_kernel():
    box = PAGE["/"].split('id="triangle-rule"', 1)[1].split("</aside>", 1)[0]
    assert "max(0, μ(x) − d<sub>j</sub>(x))" in box and "t(x) · t(y)" in box
    assert "exp(−γ‖x − y‖₂²)" in box and "exp(−γ‖x − y‖₁)" in box
    centres = np.array([0., 1., 5.])
    d = np.abs(centres[:, None] - centres)
    T = triangle(d)
    assert not np.allclose(T, T.T)  # point-to-centre scores need not be symmetric
    assert np.allclose(triangle(3 * d + 7), 3 * T)
    kernel = T @ T.T
    assert np.linalg.eigvalsh(kernel).min() >= -1e-6 and np.ptp(kernel.diagonal()) > 0


def test_the_sentences_beside_the_charts_match_the_results():
    """Panels a, b and d of the evidence page say in words what their charts show. results.json is generated and not in
    git, so this runs where `cbc report` has: after `make report`, and in every full reproduction."""
    path = ROOT / "site" / "data" / "results.json"
    R = json.loads(path.read_text()) if path.is_file() else {}
    if len(R.get("benchmark", {}).get("datasets", [])) < int(VARS["NDatasets"]):
        pytest.skip("needs the full results: run `cbc report`")
    # An older full report can have the right datasets but leave the comparison charts empty.
    planned = {f"{p['a']},{p['b']}": p["diff"] for p in R.get("planned", [])}
    for url in ("/", "/evidence/"):
        for pair in re.findall(r'data-pair="([^"]+)"', PAGE[url]):
            assert len(planned.get(pair, {})) == int(VARS["NHeldOut"]), f"{url}: missing {pair}, run cbc report"
    text, G, mean = PAGE["/evidence/"], R["granularity"], R["benchmark"]["mean"]
    single, bank = {d: dict(map(tuple, G[d]["kmeans"])) for d in G}, {d: dict(map(tuple, G[d]["scale"]))[1] for d in G}
    assert "on kin8nm, the grey line climbs with k but stops far below the pink" in text and max(single["kin8nm"].values()) < bank["kin8nm"] - 0.1
    assert "there one 2,048-cell k-means does catch the bank as benchmarked" in text and single["letter"][2048] > bank["letter"] - 0.01
    assert "(to 512 on kin8nm and Phoneme)" in text and {d for d in G if max(single[d]) == 512} == {"kin8nm", "phoneme"}

    ext, change = R["extensions"]["rows"], {}
    for d in R["benchmark"]["datasets"]:
        m, e = mean[d["id"]], ext.get(d["id"], {})
        gap = max(m["rf"], m["hgb"]) - m["linear_l2"]
        if gap > 0.005 and e.get("scf") is not None and e.get("extended+raw") is not None:
            ends = [min(1.3, max(-0.6, (v - m["linear_l2"]) / gap)) for v in (e["scf"], e["extended+raw"])]
            change.setdefault(d["domain"] == "business", {})[d["id"]] = ends[1] - ends[0]
    assert "Click <b>Business</b>: the bars are longest there" in text and np.median(list(change[True].values())) > np.median(list(change[False].values()))
    assert "where the dot covers the ring or sits just left of it" in text and all(-0.1 < change[False][d] <= 0 for d in ("kin8nm", "phoneme"))

    fewest = {d: {m: min(map(tuple, v))[1] for m, v in rows.items()} for d, rows in R["label_eff"].items()}
    assert "On Covertype, Fashion-MNIST and Letter, SCF starts below even the plain linear model" in text
    assert {d for d, s in fewest.items() if s["scf_l2"] < s["linear_l2"]} == {"covertype", "fashion_mnist", "letter"}
    assert "On California it starts above the linear model, but below random cosine features" in text
    assert fewest["california"]["linear_l2"] < fewest["california"]["scf_l2"] < fewest["california"]["rff_l2"]


def test_counts_have_neutral_fallbacks():
    # filled in from results.json; the static page must not claim a count from whichever config happened to be last
    for url in OURS:
        assert not re.search(r'data-n="(?:datasets|business)">\d', PAGE[url])
    assert 'data-n="datasets">many<' in PAGE["/evidence/"] and 'data-n="business">Several<' in PAGE["/evidence/"]


# ---------------------------------------------------------------------------------------------- sharing and installing
@pytest.mark.parametrize("url", OURS)
def test_sharing_metadata_uses_absolute_urls(url):
    base = QUARTO["website"]["site-url"].rstrip("/")
    assert f'<link rel="canonical" href="{base}{url}">' in PAGE[url]
    assert f'<meta property="og:url" content="{base}{url}">' in PAGE[url]
    assert '<meta property="og:image" content="https://' in PAGE[url]
    assert 'name="twitter:image" content="https://' in PAGE[url]
    assert 'property="og:title"' in PAGE[url] and 'property="og:description"' in PAGE[url]


def test_favicon_and_static_figure_exist():
    # hand-written, so it lives outside site/assets/img, which `cbc report` owns
    assert QUARTO["website"]["favicon"] == "site/assets/favicon.svg" and (ROOT / "site/assets/favicon.svg").is_file()
    assert 'src="/site/assets/img/fig_hero.png"' in PAGE["/"] and (ROOT / "site/assets/img/fig_hero.png").is_file()


def _install_blocks() -> list[str]:
    block = PAGE["/"][PAGE["/"].index('<div class="install">'):]
    return [re.sub(r"<.*?>", "", c) for c in re.findall(r"data-copy>Copy</button><code[^>]*>(.*?)</code>", block, re.S)]


def test_installing_is_honest_and_copies_one_command_at_a_time():
    pip, uv, sample = _install_blocks()  # Copy takes a whole block: pip and uv in one would both run when pasted
    name = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["name"]
    for command, code in (("pip install", pip), ("uv add", uv)):
        assert code == f"{command} {name}"
    assert sample.startswith("from cbc import")


def test_the_quick_start_runs():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(240, 2))
    y = (np.hypot(*X.T) > 1.1).astype(int)  # a ring round a disc: no straight line separates them
    space = {"X_train": X[:160], "y_train": y[:160], "X_test": X[160:], "y_test": y[160:]}
    exec(_install_blocks()[-1], space)
    assert space["clf"].score(X[160:], y[160:]) > 0.85
