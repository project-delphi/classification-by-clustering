"""Command line interface.

    cbc data     [--config C]                 download + cache + fingerprint datasets
    cbc run      [--config C] [-e EXP ...]    run experiments (resumable)
    cbc report   [--config C]                 aggregate, figures, LaTeX tables, site data
    cbc verify   [--config C]                 check results against the reference manifest
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


def load_config(path: str) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    base = cfg.pop("extends", None)
    if base:
        parent = load_config(str(Path(path).parent / base))
        for k, v in cfg.items():
            if isinstance(v, dict) and isinstance(parent.get(k), dict):
                parent[k] = {**parent[k], **v}
            else:
                parent[k] = v
        cfg = parent
    return cfg


def cmd_data(cfg, args):
    from . import data

    manifest = {}
    names = sorted(set(cfg["benchmark"]["datasets"]))
    for n in names:
        ds = data.load(n, cfg.get("max_n", "default"))
        manifest[n] = {"n": int(ds.X.shape[0]), "d": int(ds.X.shape[1]), "task": ds.task,
                       "classes": ds.n_classes, "fingerprint": ds.fingerprint(), "source": ds.source}
        print(f"{n:15s} {ds.X.shape!s:16s} {ds.task:15s} {manifest[n]['fingerprint']}", flush=True)
    out = Path(cfg.get("results_dir", "results")) / "data_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2))
    ref = Path("configs/data_manifest.reference.json")
    if ref.exists() and cfg.get("name") == "full":
        refm = json.loads(ref.read_text())
        bad = [k for k in manifest if k in refm and refm[k]["fingerprint"] != manifest[k]["fingerprint"]]
        if bad:
            print(f"[cbc] WARNING: data fingerprints differ from reference for: {bad}", file=sys.stderr)
        else:
            print("[cbc] data fingerprints match reference manifest", flush=True)


def cmd_run(cfg, args):
    from .experiments import EXPERIMENTS
    from .runner import run_experiments

    names = args.experiments or list(cfg.get("experiments", EXPERIMENTS))
    failures = run_experiments(cfg, names, force=args.force, only_dataset=args.dataset)
    if failures:
        print(f"[cbc] {len(failures)} task(s) failed", file=sys.stderr)
        sys.exit(1)


def cmd_report(cfg, args):
    from .report import build_report

    build_report(cfg)


def cmd_verify(cfg, args):
    from .report import verify

    sys.exit(0 if verify(cfg) else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cbc", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["data", "run", "report", "verify"])
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("-e", "--experiments", nargs="*")
    ap.add_argument("--dataset", help="restrict `run` to one dataset")
    ap.add_argument("--force", action="store_true", help="re-run tasks even if results exist")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    {"data": cmd_data, "run": cmd_run, "report": cmd_report, "verify": cmd_verify}[args.command](cfg, args)


if __name__ == "__main__":
    main()
