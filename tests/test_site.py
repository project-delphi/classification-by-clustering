"""Static checks on the microsite shell (index.qmd).

The interactive parts are JavaScript, but the things a reader loses first are static: a section with no
nav link, a number that is right for one config and wrong for another, sharing metadata that points at a
relative file, or an install line that promises PyPI. Keep those honest here.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "index.qmd").read_text()
IMAGES = ROOT / "site" / "assets" / "img"


def _nav_links() -> set[str]:
    nav = re.search(r'<div class="navsec" id="navsec">(.*?)</div>', PAGE, re.S)
    assert nav, "the section nav is missing"
    return set(re.findall(r'href="#([^"]+)"', nav.group(1)))


def test_every_section_has_a_nav_link():
    sections = set(re.findall(r'<section[^>]*\bid="([^"]+)"', PAGE))
    assert sections, "no sections found"
    assert sections <= _nav_links(), f"not in the nav: {sorted(sections - _nav_links())}"


def test_nav_anchors_have_targets():
    ids = set(re.findall(r'\bid="([^"]+)"', PAGE))
    assert _nav_links() <= ids, f"dangling nav links: {sorted(_nav_links() - ids)}"


def test_section_numbers_are_consecutive():
    nums = [int(n) for n in re.findall(r'<p class="kicker">(\d+) ·', PAGE)]
    assert nums == list(range(1, len(nums) + 1)), nums


def test_counts_have_neutral_fallbacks():
    # `cbc report` overwrites these from site/data/results.json; the static page must not claim a
    # count from whichever config happened to be last (30 vs 25 datasets, 10 vs 8 business sets).
    assert not re.search(r'data-n="(?:datasets|business)">\d', PAGE)
    assert 'data-n="datasets">many<' in PAGE
    assert 'data-n="business">several<' in PAGE


def test_sharing_metadata_uses_absolute_urls():
    assert '<meta property="og:image" content="https://' in PAGE
    assert 'name="twitter:image" content="https://' in PAGE
    quarto = (ROOT / "_quarto.yml").read_text()
    assert "favicon: site/assets/img/favicon.svg" in quarto
    assert (IMAGES / "favicon.svg").is_file()
    assert 'property="og:title"' in PAGE and 'property="og:description"' in PAGE


def test_hero_figure_and_install_are_honest():
    assert 'src="site/assets/img/fig_hero.png"' in PAGE
    assert (IMAGES / "fig_hero.png").is_file()
    assert "not PyPI" in PAGE
    assert "uv add" in PAGE
    assert ".git@main" in PAGE
