"""Build the anonymous supplementary-code archive for a double-blind submission.

Copies the library, experiments, configs, tests and raw per-task results into a fresh folder, removes the author
from pyproject.toml, writes a neutral README, then refuses to zip if any identifying string remains.

    uv run python scripts/make_supplement.py            # -> submission/supplement.zip
"""

from __future__ import annotations

import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "submission" / "supplement"
ZIP = ROOT / "submission" / "supplement.zip"
INCLUDE = ["src", "configs", "results/raw", "results/archive", "results/arrays",
           "results/data_manifest.json", "reviews/analysis_plan.md", "uv.lock", ".python-version", "scripts/fetch_tabpfn_weights.py",
           "tests/test_core.py", "tests/test_v6.py"]
# strings that would identify the authors; checked case-insensitively in every file of the archive
FORBIDDEN = ["ravi kalia", "kalia", "ravikalia", "/users/", "project-delphi", "genial", "github.com/project", "github.io",
             "classification-by-clustering"]

README = """# Supplementary code (anonymous)

Code for the submission. Every number, table and figure in the paper is produced from the per-task results
in `results/raw/` by the report step of this package.

    uv sync                                   # Python 3.12; pinned environment from uv.lock
    uv run pytest tests                       # unit tests (about 10 s)
    uv run cbc data --config configs/full.yaml   # download and fingerprint the 30 public datasets
    uv run cbc run --config configs/full.yaml    # all experiments, resumable (one JSON per task)
    uv run cbc run -e benchmark --dataset letter --config configs/full.yaml   # one experiment, one dataset
    uv run cbc report --config configs/full.yaml # figures, tables and every number, from results/raw

Modern baselines (CatBoost, RealMLP, TabM, TabPFN v2, TabICL) need `uv sync --group modern`; TabPFN v2 and TabICL
download their weights on first use. `results/raw/` holds the raw results used in the paper, so the report can be
rebuilt without rerunning the experiments. The scikit-learn estimators are `cbc.StackedClusterClassifier` and
`cbc.StackedClusterRegressor`; `bank="random-triangle"` gives random triangle codes (RTC).

## The two protocols

The paper describes a first and a final protocol. In the code, comments and file names, v1 to v5 mean the first protocol
and v6 (also "wide") means the final one. The `wide_*` benchmark parts in `results/raw/benchmark/` hold the final
protocol's fits, and `cbc report` uses them in place of the first protocol's rows. `results/archive/v6_tol1e-4/` holds the
stopped rerun at the old solver tolerance, and `results/archive/v6_cap5000/` the results that the higher iteration limit
replaced. `cbc verify` checks first-protocol rows only.

`reviews/analysis_plan.md` is the analysis plan, with its amendment. "Review" in comments and file names means the authors' own
internal review before this submission, not a review at another venue.

Layout: `src/cbc/` (library, experiments, statistics), `configs/` (experiment configurations and the dataset
fingerprint manifest), `results/` (per-task results), `reviews/analysis_plan.md`, `tests/`.
"""


def main() -> int:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)
    for rel in INCLUDE:
        src = ROOT / rel
        dst = OUT_DIR / rel
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    py = (ROOT / "pyproject.toml").read_text()
    py = re.sub(r"authors\s*=\s*\[[^\]]*\]\n", 'authors = [{ name = "Anonymous" }]\n', py)
    # the PyPI name, links and licence file all lead to the author; the archive installs under the import name instead
    py = re.sub(r"\[project\.urls\]\n(?:.+\n)*\n", "", py)
    py = re.sub(r"# The name on PyPI.*\n|license(?:-files)?\s*=.*\n", "", py)
    (OUT_DIR / "pyproject.toml").write_text(py.replace("classification-by-clustering", "cbc"))
    lock = OUT_DIR / "uv.lock"
    lock.write_text(lock.read_text().replace("classification-by-clustering", "cbc"))
    (OUT_DIR / "README.md").write_text(README)

    bad = []
    for f in OUT_DIR.rglob("*"):
        if f.is_file():
            text = f.read_text(errors="ignore").lower()
            bad += [(f.relative_to(OUT_DIR), s) for s in FORBIDDEN if s in text]
    if bad:
        for f, s in bad:
            print(f"identifying string {s!r} in {f}", file=sys.stderr)
        return 1
    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT_DIR.rglob("*")):
            if f.is_file():
                z.write(f, Path("supplement") / f.relative_to(OUT_DIR))
    print(f"wrote {ZIP.relative_to(ROOT)} ({ZIP.stat().st_size / 1e6:.1f} MB), no identifying strings found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
