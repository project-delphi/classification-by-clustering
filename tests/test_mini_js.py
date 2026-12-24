"""The browser's small copy of the method (site/assets/js/mini.js) against the Python it copies.

The front page and the student guide's figures compute with mini.js while the reader drags. If it drifted from the
library, they would teach something the paper does not do. Needs node; skipped without it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge

from cbc.encoders import triangle
from cbc.stats import hodges_lehmann, holm, sign_test

JS = Path(__file__).resolve().parents[1] / "site" / "assets" / "js"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


def js(body: str, module: str = "mini.js", **data) -> dict:
    """Run ``body`` with everything ``module`` exports and the keyword arguments in scope; it returns an object."""
    script = f"""import * as M from {json.dumps((JS / module).as_uri())};
const D = {json.dumps(data)};
const f = new Function("M", "D", "with (M) with (D) {{ " + {json.dumps(body)} + " }}");
process.stdout.write(JSON.stringify(f(M, D)));"""
    out = subprocess.run([NODE, "--input-type=module", "-"], input=script, capture_output=True, text=True, check=True, timeout=120)
    return json.loads(out.stdout)


RNG = np.random.default_rng(0)
X, C = RNG.normal(size=(60, 3)), RNG.normal(size=(7, 3))
Y = np.sin(X[:, 0]) + 0.1 * RNG.normal(size=60)


def test_codes_match_the_library():
    got = js("return {tri: X.map((x) => triangle(x, C)), hot: X.map((x) => oneHot(x, C))}", X=X.tolist(), C=C.tolist())
    dist = np.linalg.norm(X[:, None] - C[None], axis=2)
    assert np.allclose(got["tri"], triangle(dist), atol=1e-6)
    assert (np.argmax(got["hot"], axis=1) == dist.argmin(axis=1)).all() and np.sum(got["hot"]) == len(X)


@pytest.mark.parametrize("penalty", [1e-3, 1.0])
def test_ridge_matches_scikit_learn(penalty):
    Z = triangle(np.linalg.norm(X[:, None] - C[None], axis=2)).astype(float)
    got = js("""const m = ridge(Z, Y, penalty), z = new Float64Array(C.length);
        return {w: m.w, b: m.b, f: Z.map((r) => m.predict(r)), g: X.map((x) => triangleScore(x, C, m.w, m.b, z)), r2: r2(Y, Z.map((r) => m.predict(r)))}""",
             X=X.tolist(), C=C.tolist(), Z=Z.tolist(), Y=Y.tolist(), penalty=penalty)
    want = Ridge(alpha=penalty).fit(Z, Y)
    assert np.allclose(got["w"], want.coef_, atol=1e-7) and got["b"] == pytest.approx(want.intercept_, abs=1e-7)
    assert np.allclose(got["f"], want.predict(Z), atol=1e-7) and np.allclose(got["g"], got["f"], atol=1e-5)
    assert got["r2"] == pytest.approx(want.score(Z, Y))


def test_kmeans_reaches_a_fixed_point_as_good_as_scikit_learns():
    pts = np.concatenate([RNG.normal(size=(40, 2)) * 0.3 + c for c in ([0, 0], [4, 0], [0, 4], [4, 4])])
    got = js("const {C, lab} = kmeans(P, 4, rng(3), 100); return {C, lab: Array.from(lab)}", P=pts.tolist())
    centres, lab = np.array(got["C"]), np.array(got["lab"])
    assert all(np.allclose(centres[j], pts[lab == j].mean(0)) for j in range(4))  # each centre is its cell's mean
    inertia = ((pts - centres[lab]) ** 2).sum()
    assert inertia == pytest.approx(KMeans(4, n_init=10, random_state=0).fit(pts).inertia_, rel=1e-6)


def test_picking_centres_is_a_draw_without_replacement():
    got = js("const n = new Array(6).fill(0), r = rng(1); for (let i = 0; i < 6000; i++) pick(P, 3, r).forEach((p) => n[p[0]]++);"
             "return {n, one: pick(P, 6, r).map((p) => p[0])}", P=[[i] for i in range(6)])
    assert sorted(got["one"]) == list(range(6))
    assert np.allclose(np.array(got["n"]) / 6000, 0.5, atol=0.03)  # every row is equally likely


@pytest.mark.parametrize("n, shift", [(5, 0.0), (22, 0.4), (22, 1.5)])
def test_the_tests_match_cbc_stats(n, shift):
    d = np.round(RNG.normal(size=n) + shift, 1)
    d[:2] = 0  # ties
    ps = RNG.uniform(size=5) ** 3
    got = js("return {s: signTest(d), h: hodgesLehmann(d), a: holm(ps)}", d=d.tolist(), ps=ps.tolist())
    assert got["s"]["p"] == pytest.approx(sign_test(d))
    assert (got["s"]["wins"], got["s"]["ties"], got["s"]["losses"]) == ((d > 0).sum(), (d == 0).sum(), (d < 0).sum())
    assert [got["h"][k] for k in ("est", "lo", "hi")] == pytest.approx(hodges_lehmann(d))
    assert got["a"] == pytest.approx(list(holm(dict(enumerate(ps))).values())) or got["a"] == pytest.approx([holm(dict(enumerate(ps)))[i] for i in range(5)])


def test_what_the_front_page_says_about_its_own_demo():
    """Four sets of 16 centres, drawn as home.js draws them: random sets win, because k-means runs keep finding the same
    places. The k-means centres are not to blame: one run for all 64 centres beats the random pick."""
    home = (JS / "home.js").read_text()
    for setting in ("PENALTY = 1e-3", "TURNS = 2.5 * 2 * Math.PI", "SIZE = 16", "spirals(500", "rng(1000 * seed + s)"):
        assert setting in home
    got = js("""const T = 2.5 * 2 * Math.PI, make = (n, r) => { const X = [], y = []; for (let i = 0; i < n; i++) {
        const t = Math.sqrt(r()) * T, s = i % 2 ? -1 : 1; X.push([(s * 3 * t * Math.cos(t)) / T + 0.0833 * gauss(r), (s * 3 * t * Math.sin(t)) / T + 0.0833 * gauss(r)]); y.push(i % 2 ? 1 : -1); } return {X, y}; };
      const tr = make(500, rng(7)), te = make(1000, rng(8)), out = {random: [], kmeans: [], single: [], gap: {random: [], kmeans: []}};
      const score = (sets) => { const code = (x) => sets.flatMap((C) => triangle(x, C)), rows = tr.X.map(code), top = Math.max(...rows.flat());
        const m = ridge(rows.map((q) => q.map((v) => v / top)), tr.y, 1e-3);
        return te.X.filter((x, i) => m.predict(code(x).map((v) => v / top)) > 0 === te.y[i] > 0).length / 1000; };
      const near = (A, B) => A.reduce((t, a) => t + Math.min(...B.map((b) => Math.hypot(a[0] - b[0], a[1] - b[1]))), 0) / A.length;
      for (let seed = 21; seed <= 26; seed++) {
        const S = {random: [0, 1, 2, 3].map((s) => pick(tr.X, 16, rng(1000 * seed + s))), kmeans: [0, 1, 2, 3].map((s) => kmeans(tr.X, 16, rng(1000 * seed + s)).C)};
        for (const kind of ["random", "kmeans"]) { out[kind].push(score(S[kind])); out.gap[kind].push(near(S[kind][1], S[kind][0])); }
        out.single.push(score([kmeans(tr.X, 64, rng(seed)).C])); }
      return out;""")
    assert np.mean(got["random"]) > np.mean(got["kmeans"]) + 0.02 and np.mean(got["random"]) > 0.8
    assert np.mean(got["single"]) > np.mean(got["random"]) + 0.02
    assert np.mean(got["gap"]["kmeans"]) < 0.7 * np.mean(got["gap"]["random"])  # "the runs find similar places"
