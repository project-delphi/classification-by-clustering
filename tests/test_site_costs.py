"""Check the separate site profile without fitting any models."""

import itertools
import json
import shutil
import subprocess
from pathlib import Path
from statistics import median

import pytest

from cbc.report import site_costs
from cbc.report_v6 import EXPLORATION

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"


def test_profile_covers_the_same_splits_at_every_setting():
    profile = json.loads((SITE / "cost-profile.json").read_text())
    assert profile["dataset"] == "higgs" and profile["dataset"] in EXPLORATION
    manifest = json.loads((ROOT / "configs" / "data_manifest.reference.json").read_text())["higgs"]
    assert (profile["fingerprint"], profile["original_d"]) == (manifest["fingerprint"], manifest["d"])
    chart = site_costs(profile)
    raw = {(n, d, m, method, seed): (correct, seconds, peak) for n, d, m, method, seed, correct, seconds, peak in profile["rows"]}
    dims = [{row[field] for row in chart["rows"]} for field in ("n", "d", "m")]
    assert all(len(axis) >= 3 for axis in dims) and min(dims[1]) == profile["original_d"]
    assert set(raw) == set(itertools.product(*dims, ["rtc", "nystrom", "rff", "anchor"], profile["seeds"]))
    for row in chart["rows"]:
        runs = [raw[row["n"], row["d"], row["m"], row["method"], seed] for seed in profile["seeds"]]
        correct, seconds, peak = zip(*runs, strict=True)
        assert row["accuracy"] == sum(correct) / (len(runs) * profile["n_test"])
        assert row["seconds"] == median(seconds) > 0
        assert row["mib"] == median(peak) / 2**20 > 0
    with pytest.raises(ValueError, match="seeds"):
        site_costs({**profile, "rows": profile["rows"][1:]})
    generated = SITE / "data" / "costs.json"
    if generated.is_file():
        assert json.loads(generated.read_text()) == chart


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_frontier_changes_with_cost_and_preserves_exact_ties():
    module = (SITE / "assets" / "js" / "costs.js").as_uri()
    script = f"""
    globalThis.matchMedia = () => ({{ matches: false }});
    const {{ frontier, comparison }} = await import({json.dumps(module)});
    const rows = [
      [3, 10, .91], [1, 40, .80], [2, 30, .80], [3, 20, .90], [1, 40, .80], [4, 50, .91001]
    ].map(([seconds, mib, accuracy], i) => ({{ seconds, mib, accuracy, i, method: "rtc", m: 64 }}));
    const best = frontier(rows, "seconds");
    if (!comparison(rows[2], best, "seconds").includes("1.000 s")) throw Error("Missed cheaper tie");
    if (!comparison(rows[1], best, "seconds").includes("3.000 s")) throw Error("Missed next step");
    if (!comparison(rows[5], best, "seconds").includes("highest accuracy")) throw Error("Missed last step");
    console.log(JSON.stringify(["seconds", "mib"].map(axis => frontier(rows, axis).map(r => r.i))));
    """
    result = subprocess.run(["node", "--input-type=module", "-"], input=script, text=True, capture_output=True,
                            check=True, timeout=10)
    assert json.loads(result.stdout) == [[1, 4, 0, 5], [0, 5]]
