"""The student guide's worked examples: the numbers it prints by hand must be the numbers the code gives."""

import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import yaml
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from cbc import report
from cbc.encoders import triangle
from cbc.stats import sign_test

ROOT = Path(__file__).resolve().parent.parent
GUIDE = (ROOT / "companion" / "index.qmd").read_text()
LINE = np.array([0.0, 3.0, 6.0, 9.0])


def code(x):
    return triangle(np.abs(np.atleast_1d(np.asarray(x, float))[:, None] - LINE))


def stair_score(x):
    return np.hstack(report.stair_code(x)) @ np.concatenate(report.STAIR_WEIGHTS) + report.STAIR_INTERCEPT


def test_staircase_weights_are_a_small_penalty_ridge_fit():
    x = (np.arange(200_000) + 0.5) / 200_000
    fit = Ridge(alpha=1e-3).fit(np.hstack(report.stair_code(x)), x)
    assert np.allclose(fit.coef_, np.concatenate(report.STAIR_WEIGHTS), atol=6e-4)
    assert fit.intercept_ == pytest.approx(report.STAIR_INTERCEPT, abs=6e-4)
    for cuts, block in zip(report.STAIR_CUTS, report.stair_code(x)):  # panel (b): fitted alone, a step is a midpoint
        edges = np.array([0.0, *cuts, 1.0])
        alone = Ridge(alpha=1e-3).fit(block, x).predict(block)
        assert np.allclose(alone, block @ (edges[:-1] + edges[1:]) / 2, atol=1e-3)


def test_staircase_scores_match_the_table():
    mids, scores = [0.1, 0.30, 0.34, 0.6, 0.7, 0.9], [0.125, 0.290, 0.415, 0.585, 0.710, 0.875]
    assert stair_score(mids) == pytest.approx(scores)
    table = re.search(r"\| Interval \|.*?\{#tbl-steps\}", GUIDE, re.S).group(0)
    assert re.findall(r"\| (0\.\d+) \|\n", table) == [f"{s:.3f}" for s in scores]


def test_slope_inside_a_cell():
    w = np.array([0, 2, 1, 0])
    assert (code([3, 3.5, 4]) @ w).tolist() == [6, 5.5, 5]


def test_one_point_scored_two_ways():
    train, y = code([3, 4]), np.array([2.0, -2.0])
    m = Ridge(alpha=1).fit(train, y)
    assert m.coef_ == pytest.approx([0, 1, -1, 0]) and m.intercept_ == pytest.approx(-2)
    a = y - m.predict(train)  # the residuals over lambda, with lambda = 1
    assert a == pytest.approx([1, -1])
    assert (code(5) @ train.T)[0].tolist() == [3, 4]
    assert a @ (code(5) @ train.T)[0] + m.intercept_ == pytest.approx(m.predict(code(5))[0]) == pytest.approx(-3)


def test_similarities_alone_fix_the_coefficients():
    K = code([3, 4]) @ code([3, 4]).T
    assert K.tolist() == [[9, 6], [6, 5]]
    system = np.block([[K + np.eye(2), np.ones((2, 1))], [np.ones((1, 2)), np.zeros((1, 1))]])
    assert np.linalg.solve(system, [2, -2, 0]) == pytest.approx([1, -1, -2])
    assert np.linalg.solve(system, [6, 2, 0]) == pytest.approx([1, -1, 2])  # raising both labels moves only b


def test_four_point_example():
    table, after = re.search(r"\| Point \| P1 .*?\n\n", GUIDE, re.S), r"\\mu_(\d)=\((\d+),(\d+)\)"
    xy = np.array(re.findall(r"\((\d+), (\d+)\)", table.group(0)), float)
    centres = np.array([m[1:] for m in sorted(set(re.findall(after, GUIDE[table.end():])))], float)
    assert xy.shape == (4, 2) and centres.tolist() == [[2, 0], [7, 0], [9, 12]]
    t = triangle(np.linalg.norm(xy[:, None] - centres[None], axis=2))
    assert t @ np.array([0.5, 1.5, 1.64]) - 3.5 == pytest.approx([1, 3, 8, 4], abs=0.021)
    # view 4: the P2-P4 triangle similarity per centre, averaged over every draw of 2, 3 or 4 of the points
    gaps = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    codes = {k: [triangle(gaps[:, d]) for d in combinations(range(4), k)] for k in (2, 3, 4)}
    assert [round(np.mean([c[1] @ c[3] / k for c in v]), 1) for k, v in codes.items()] == [4.6, 3.7, 2.6]


def test_property_checks():
    assert np.allclose(code([4.49, 4.51]), [[0, 1.51, 1.49, 0], [0, 1.49, 1.51, 0]], atol=1e-6)
    assert np.allclose(code(9), code(100)) and np.allclose(code(9), [0, 0, 1.5, 4.5])
    assert (triangle(np.array([[1.0, 2, 3, 20], [1, 18, 19, 20]])) > 0).sum(1).tolist() == [3, 1]
    assert code(np.arange(10)).max() == 4.5
    assert code([7.5, -100]).tolist() == [[0, 0, 2.25, 2.25], [4.5, 1.5, 0, 0]]  # Question 7
    assert np.diff(code([3, 4]) @ [0, 1, 3, 0]).tolist() == [2]  # Question 8


def test_the_lab_runs_and_prints_what_it_says(capsys):
    lab, route_two = (re.search(r"```\{\.python #%s\}\n(.*?)```" % name, GUIDE, re.S).group(1)
                      for name in ("lab", "route-two"))
    space: dict = {}
    exec(compile(lab, "lab", "exec"), space)
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "[[0. 1. 0. 0.]] [[1.5 2.5 0.  0. ]]"
    assert [round(float(v), 6) for v in out[2:4]] == [-3, -3]
    assert out[4:6] == ["one-hot 0.32", "triangle 0.53"]
    space["centres"] = np.linspace(0, 9, 12)  # as left behind by "things to try": route two sets its own centres
    exec(compile(route_two, "route-two", "exec"), space)
    assert [round(float(v), 6) for v in re.findall(r"-?\d+\.?\d*", capsys.readouterr().out)] == [3, 4, -3]
    space["centres"] = np.append(LINE, 30.0)  # "add a fifth centre at 30"
    assert space["triangle"](2)[0] == pytest.approx([6.4, 7.4, 4.4, 1.4, 0])
    # "for each n from 5 to 12": the triangle code reaches 0.95 at once, the one-hot code only at the end
    reached = {}
    for n in range(5, 13):
        space["centres"] = np.linspace(0, 9, n)
        for name in ("one_hot", "triangle"):
            row = space[name](space["x"])
            if Ridge(alpha=0.001).fit(row, space["y"]).score(row, space["y"]) >= 0.95:
                reached.setdefault(name, n)
    assert reached == {"triangle": 5, "one_hot": 12}


def test_internal_links_have_a_target():
    ids = set(re.findall(r"\{#([\w-]+)", GUIDE)) | set(re.findall(r"^#\| label: ([\w-]+)", GUIDE, re.M))
    assert set(re.findall(r"\]\(#([\w-]+)\)", GUIDE)) <= ids
    # Quarto cannot number an unnumbered section, so those need a plain link, not an @reference
    numbered = ids - set(re.findall(r"\{#(sec-[\w-]+)[^}]*\.unnumbered", GUIDE))
    assert set(re.findall(r"@((?:sec|tbl|fig|lem)-[\w-]*\w)", GUIDE)) <= numbered


def test_worded_verdicts_match_the_generated_ones():
    """The guide puts a few results into words. If a rerun changes one of them this fails: rewrite the sentence."""
    v = yaml.safe_load((ROOT / "_variables.yml").read_text())
    ltc, scf, local, nys, pca = five = ("RscLTwoVsKmtriLTwo", "RscLTwoVsScfLTwo", "RscLocalLTwoVsScfLocalLTwo",
                                        "RscLTwoVsNystromLTwo", "LinearPcaLTwoVsLinearLTwo")
    better, none = "RTC better", "no difference shown"
    assert [v[f"Ho{k}Verdict"] for k in five] == [better, better, none, "Nyström better", none]
    assert v[f"Nar{ltc}Verdict"] == v[f"Nar{nys}Verdict"] == none  # "passed only under the final protocol"
    assert (v[f"Sens{ltc}Verdict"], v[f"Sens{nys}Verdict"]) == (better, none)  # without the split-sensitive datasets
    assert max(five, key=lambda k: abs(float(v[f"Ho{k}HL"]))) == scf  # "the largest of the five planned comparisons"
    for size in (-float(v[f"Ho{nys}HL"]), float(v["LmHoNtriRandomVsTriRandomHLHi"])):
        assert 0.4 <= size <= 0.6  # "about half a point"
    # the annotated row says that the raw p times this factor is the Holm p, which a running maximum could break
    holm = int(v[f"Ho{ltc}HolmFactor"]) * float(v[f"Ho{ltc}SignPRaw"])
    assert holm == pytest.approx(float(v[f"Ho{ltc}SignP"]), abs=1e-3)


def test_guide_figures_exist():
    for name in re.findall(r"\.\./paper/figures/(\w+)\)", GUIDE):
        assert (ROOT / "paper" / "figures" / f"{name}.png").exists(), name
        assert (ROOT / "paper" / "figures" / f"{name}.pdf").exists(), name


def test_every_question_has_an_answer():
    """guide.js puts each answer under its question by its number, so the two lists must match one to one."""
    questions, answers = GUIDE.split("# Answers to the questions {#sec-answers", 1)
    answers = answers.split("\n# ", 1)[0]
    boxes = "".join(re.findall(r"^::: \{[^}]*\.callout-tip\}\n(.*?)^:::$", questions, re.S | re.M))
    for label in (r"(\d+)\. ", r"- \*\*([VTF]\d+)\.\*\*"):
        asked, answered = (re.findall("^" + label, part, re.M) for part in (boxes, answers))
        assert asked == list(dict.fromkeys(asked)) and sorted(asked) == sorted(answered)
    assert re.findall(r"^(\d+)\. ", boxes, re.M) == [str(n) for n in range(1, 35)]
    # a line of a bullet that starts with "(b)" becomes a list of its own, and guide.js would take that for question 2
    assert not re.search(r"^  \(?(?:\d+|[a-zA-Z]|[ivx]+)[.)] ", boxes + answers, re.M)


def test_the_table_of_sittings_sends_readers_to_main_route_questions():
    """A sitting lists only the questions that can be answered without its optional sections."""
    rows = re.findall(r"^\| \[(\d)\. .*?\| ([^|]*) \|$", GUIDE[GUIDE.index("| Sitting "):], re.M)[:5]
    assert [n for n, _ in rows] == list("12345")
    for _, cell in rows:
        for words, box in re.findall(r"\[([^]]+)\]\(#(questions-\w+)\)", cell):
            ends = [w.strip() for w in re.split(r" to |,", words)]
            body = re.search(r"^::: \{#%s \.callout-tip\}\n(.*?)^:::$" % box, GUIDE, re.S | re.M).group(1)
            route = re.findall(r"^(?:- \*\*)?([VTF]?\d+)\.", body.split("*After the optional")[0], re.M)
            assert (route[0], route[-1]) == (ends[0], ends[-1]), box


def test_optional_sections_say_what_they_hold():
    marked = re.findall(r"^#+ .*\{(.*\.extra.*)\}$", GUIDE, re.M)
    assert len(marked) > 10 and all(re.search(r'#sec-[\w-]+ .*gist="[^"]{20,}\."$', m) for m in marked)


def test_the_questions_that_close_a_sitting():
    ends = re.findall(r"^::: \{\.sitting-end\}\n(.*?)^:::$", GUIDE, re.S | re.M)
    answers = [" ".join(" ".join(re.findall(r"\[([^][]*)\]\{\.reveal\}", e)).split()) for e in ends]
    assert len(ends) == 5 and stair_score([0.6]) == pytest.approx([0.585]) and answers[0] == "It comes to 0.585."
    assert code(7).tolist() == [[0, 0, 2.5, 1.5]] and answers[1] == "It is $(0,0,2.5,1.5)$."
    assert code(8)[0] @ [0, 1, -1, 0] - 2 == pytest.approx(-4) and answers[2] == "Both give $-4$."


def test_the_true_or_false_list_holds_both():
    answers = re.findall(r"^- \*\*F(\d)\.\*\* (True|False)[.,]", GUIDE, re.M)
    assert [n for n, _ in answers] == list("12345678") and sum(v == "True" for _, v in answers) == 3


def test_the_project_runs_and_random_centres_win_as_often_as_it_says(capsys):
    block = re.search(r"```\{\.python #project\}\n(.*?)```", GUIDE, re.S).group(1)
    space: dict = {}
    exec(compile(block, "project", "exec"), space)
    first, second = space["differences"], [space["one_dataset"](seed) for seed in range(10, 20)]
    assert capsys.readouterr().out.startswith("[")
    assert (sum(d > 0 for d in first), sum(d > 0 for d in second)) == (8, 5) and np.mean(first) == pytest.approx(9.7, abs=0.5)
    text = " ".join(GUIDE.split())
    assert "random centres won 8 of the 10, by nearly ten points on average" in text and "Random centres won 5 of the 10" in text
    assert f"{sign_test(np.array(first)):.2f}" == "0.11"
    with threadpool_limits(1):  # small fits: one thread is several times faster than ten
        more = np.array([space["one_dataset"](seed) for seed in range(20, 220)])
    assert "random centres won 125 of them, by nearly four points on average" in text
    assert abs(sum(more > 0) - 125) <= 3 and 3.5 < more.mean() < 4 and np.mean(first) > 2 * more.mean() and sign_test(more) < 0.01
