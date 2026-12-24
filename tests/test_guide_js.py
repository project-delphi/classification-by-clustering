"""The student guide's moving figures (site/assets/js/worked.js) against the numbers and claims in the guide's text.

A figure and the sentence beside it are written in different languages. These tests hold them together: a figure must
start from the guide's own worked example, and "What you should see" must be what the reader sees. Needs node.
"""

from __future__ import annotations

import json
import re
import subprocess

import numpy as np
import pytest
from test_guide import GUIDE, ROOT, code
from test_mini_js import JS, NODE, js

from cbc import report

pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


def worked(body: str, **data):
    return js("return " + body, module="worked.js", **data)


def seen(figure: str) -> str:
    """What the guide says the reader should see in this figure, on one line."""
    block = GUIDE[GUIDE.index(f"{{#{figure} .live}}"):]
    return " ".join(re.search(r"What you should see</summary>\n```(.*?)```\{=html\}", block, re.S).group(1).split())


def test_every_figure_in_the_guide_is_drawn_and_every_drawing_is_used():
    drawn = re.search(r"const FIGURES = \{(.*?)\};", (JS / "figures.js").read_text()).group(1)
    assert set(re.findall(r'"(live-\w+)"', drawn)) == set(re.findall(r"\{#(live-\w+) \.live\}", GUIDE))
    for name in ("guide.js", "figures.js", "worked.js"):
        subprocess.run([NODE, "--check", JS / name], check=True, timeout=60)


def test_the_staircase_starts_from_the_table_and_a_copy_changes_nothing():
    got = worked("(() => { const all = {}; for (const k in FOURTH) { const s = staircase(k === 'none' ? CUTS : [...CUTS, "
                 "FOURTH[k]]); all[k] = {w: s.weights, b: s.b, n: s.walls.length + 1, f: at.map(s.score)}; } return all; })()",
                 at=[0.1, 0.30, 0.34, 0.6, 0.7, 0.9])
    assert [w for block in got["none"]["w"] for w in block] == pytest.approx(np.concatenate(report.STAIR_WEIGHTS))
    assert got["none"]["b"] == report.STAIR_INTERCEPT
    assert got["none"]["f"] == got["copy"]["f"] == [0.125, 0.290, 0.415, 0.585, 0.710, 0.875]
    assert [got[k]["n"] for k in ("none", "copy", "fresh")] == [6, 6, 8]


def test_the_line_figures_agree_with_the_examples():
    xs = [2, 4, 7, 8, 8.5, 13]
    assert np.allclose(worked("xs.map((x) => row(x))", xs=xs), code(xs), atol=1e-6)
    # one prediction, two routes: the example at 5, the same with both labels 4 higher, the sitting's last question at 8
    for x, y, lam, want in [(5, [2, -2], 1, -3), (5, [6, 2], 1, 1), (8, [2, -2], 1, -4), (9, [2, -2], 1, -3.5)]:
        r = worked("twoRoutes(x, y, lam)", x=x, y=y, lam=lam)
        assert r["one"] == pytest.approx(r["two"]) == pytest.approx(want)
    assert worked("twoRoutes(9, [2, -2], 1)")["sim"][0] == pytest.approx(0)  # "one training point loses its say"
    assert all(abs(worked("twoRoutes(x, [2, -2], 100)", x=x)["one"]) < 0.2 for x in range(10))  # near the average label


def test_the_wave_figure_shows_what_the_guide_says():
    fit = ("(() => { const d = samples(60, 3), t = samples(1000, 1003), go = (kind, k, code, lam, draw) => { const m = "
           "fitWave(d, centresFor(kind, k, d.x, draw), code, lam); return [m.score(d), m.score(t)]; }; return JOBS.map((j) => go(...j)); })()")
    def scores(*jobs):
        return np.round(js("return " + fit, module="worked.js", JOBS=list(jobs)), 2)
    tent, box, boxes = scores(["even", 8, "triangle", 0.01, 1], ["even", 8, "one-hot", 0.01, 1], ["even", 40, "one-hot", 0.01, 1])
    assert tent[1] > box[1] + 0.05  # 1. the triangle code follows the wave better
    assert boxes[0] > box[0] and boxes[1] < box[1]  # 2. more cells: up on the fitted dots, down on new ones
    assert (scores(["even", 8, "triangle", 1000, 1]) < 0.1).all()  # 3. a flat line
    few, many = (scores(*[["random", k, "triangle", 0.01, draw] for draw in range(1, 13)])[:, 1] for k in (4, 40))
    assert np.ptp(few) > 0.3 and np.ptp(many) < 0.1  # 4. the luck of the draw matters with 4 centres
    for k in (2, 3, 4, 6, 8, 12, 16, 24, 32, 40):  # "k-means does at least as well on average at every number of centres"
        by_kind = [scores(*[[kind, k, "triangle", 0.01, draw] for draw in range(1, 13)])[:, 1].mean() for kind in ("kmeans", "random")]
        assert by_kind[0] >= by_kind[1] - 0.005
    ceiling = js("const t = samples(1000, 1003), y = t.y, m = y.reduce((p, q) => p + q) / 1000; return 1 - y.reduce((s, v, i) => s "
                 "+ (v - wave(t.x[i])) ** 2, 0) / y.reduce((s, v) => s + (v - m) ** 2, 0)", module="worked.js")
    assert round(ceiling, 2) == 0.85  # "even the dashed curve itself scores only about 0.85 on new dots"


def test_the_poll_of_walls_says_what_the_guide_says():
    ten, hundred = worked("[10, 100].map(poll([4, 6], []).usual)")
    assert ten > 0.1 and f"usually within about {hundred:.2f}" in seen("live-walls")  # "ten are still often off by 0.1 or more"
    gaps = [0, 2, 5, 10]  # "from 1 for two equal points to 0 for points at the two ends", in a straight line
    assert worked("gaps.map((g) => poll([g, 0], []).exact)", gaps=gaps) == pytest.approx([1 - g / 10 for g in gaps])
    u = np.random.default_rng(0).random(4000).tolist()
    anywhere, near = worked("[false, true].map((near) => poll([4, 6], u.map((v) => wallAt(v, near))).share)", u=u)
    walls = 10 * np.array(u)
    assert np.allclose(anywhere, np.cumsum((walls <= 4) | (walls >= 6)) / np.arange(1, 4001)) and abs(anywhere[-1] - 0.8) < 0.02
    assert set(near) == {0}  # "the same as its first wall: 0"


def test_the_hiker_stops_where_the_guide_says():
    text, bottom = seen("live-hiker"), worked("VALLEY")
    a, b = worked("[hike(4, 1e-4), hike(4, 1e-6)]")
    assert a["why"] == "altimeter" and f"a weight of about {a['w']:.1f}" in text and f"at about {bottom:.1f}" in text
    assert f"about {float(f'{a["slope"] / 1e-4:.0e}'):.0f} times the tolerance" in text
    assert (a["w"], a["steps"]) == (b["w"], b["steps"])  # a stricter tolerance changes nothing
    lost, way = worked("[(height(0) - height(w)) / (height(0) - height(VALLEY)), w / VALLEY]", w=a["w"])
    assert round(lost, 2) == 0.99 and 0.6 < way < 2 / 3  # "99% of its drop", "less than two thirds of its way"
    first = next(d for d in range(2, 11) if worked("hike(d, 1e-4).why", d=d) == "slope")
    assert f"From about {first} decimals on" in text
    here, on = worked("[1e-4, 1e-5].map((t) => hike(10, t).w)")
    assert f"With 10 decimals, a tolerance of $10^{{-5}}$ takes the hiker from {here:.2f} on to {on:.2f}." in text


def test_the_verdict_figure_follows_the_report_and_breaks_where_the_guide_says():
    path = ROOT / "site" / "data" / "results.json"
    planned = json.loads(path.read_text()).get("planned", []) if path.is_file() else []
    if not planned or len(planned[0]["diff"]) < 22:
        pytest.skip("needs the full results: run `cbc report`")
    got = worked("judge(P)", P=planned)
    for row, mine in zip(planned, got, strict=True):
        assert [mine[k] for k in ("wins", "ties", "losses")] == [row[k] for k in ("win", "tie", "loss")]
        assert [mine[k] for k in ("est", "lo", "hi")] == pytest.approx([row[k] for k in ("hl", "lo", "hi")], abs=0.0051)
        assert mine["corrected"] == pytest.approx(row["p"], abs=5e-4)
        assert (mine["better"] is not None) == row["verdict"].endswith("better")

    def needed(i: int, sign: int) -> int:
        """How many of the leader's wins, largest first, must go before the verdict does."""
        wins = sorted((d for d, v in planned[i]["diff"].items() if sign * v > 0), key=lambda d: -sign * planned[i]["diff"][d])
        return next(n for n in range(len(wins)) if not worked("judge(P, new Set(gone))[i].better", P=planned, gone=wins[:n], i=i))

    word = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}
    names = [(r["a"], r["b"]) for r in planned]
    first, second = needed(names.index(("rsc_l2", "kmtri_l2")), 1), needed(names.index(("rsc_l2", "nystrom_l2")), -1)
    assert re.match(rf"1\. {word[first]}\. .* 2\. {word[second]}\. 3\. ", seen("live-verdict"))
    pca = names.index(("linear_pca_l2", "linear_l2"))  # 3. one dataset turns "no difference shown" into "Linear better"
    assert [worked("judge(P, new Set(gone))[i].better", P=planned, gone=g, i=pca) for g in ([], ["taiwan_bankruptcy"])] == [None, "b"]
