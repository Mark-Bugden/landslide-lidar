"""Build the improvement splits (task I-01; PLAN_IMPROVEMENT.md §4): 5 outer folds, the inner-validation blocks of
every run and the dev sheets. CPU only, a few seconds.

Reads (never writes) the replication's `data/derived/sheets.parquet`, the config hash in `data/derived/splits.json`
and, for D0 row counts, `data/dataset/meta.csv`. Writes:
- `data/improve/splits.json` (gitignored): the lists, with the config hash and the hash of its `splits` block;
- `results/improve/splits_summary.json` (tracked): counts, sheet numbers, kraj and opaque block ids only. No
  geometry, coordinates or distances (BRIEF.md "Constraints").

A re-run gives byte-identical files (no timestamps). `--out DIR` writes DIR/splits.json and DIR/splits_summary.json
instead, e.g. to check that.

    uv run python scripts/build_improve_splits.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

from landslide import sheets as S
from landslide.config import config_hash, frozen_hash, load_config
from landslide.improve import splits as IS
from landslide.improve.config import improve_hash, load_improve_config, splits_hash
from landslide.improve.paths import ImprovePaths
from landslide.logs import get_logger, setup_logging
from landslide.splits import stage2_sheets

log = get_logger("build_improve_splits")


def _git_commit(root: Path) -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=root).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write(p: Path, obj: object) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(S.to_jsonable(obj), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ip = ImprovePaths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None, help="write both files under this directory instead")
    args = ap.parse_args(argv)
    setup_logging(ip.logs / "build_improve_splits.log")

    cfg = load_improve_config()
    base = load_config()
    base_hash = config_hash(base)
    if base_hash != cfg["base"]["config_hash"] or base_hash != frozen_hash():
        log.error("the replication config hash %s differs from improve.json's base (%s) or the frozen hash (%s)",
                  base_hash, cfg["base"]["config_hash"], frozen_hash())
        return 2
    derived = ip.base.derived
    rep_splits = json.loads((derived / "splits.json").read_text(encoding="utf-8"))
    if rep_splits["config_hash"] != base_hash:
        log.error("data/derived/splits.json was built under config %s, not the frozen %s",
                  rep_splits["config_hash"], base_hash)
        return 2

    sheets = gpd.read_parquet(ip.base.sheets_parquet)
    meta = pd.read_csv(ip.base.meta_csv, usecols=["sheet", "source"]) if ip.base.meta_csv.exists() else None
    splits, summary = IS.build(sheets, cfg, stage2_sheets(base), meta)

    chash, shash = improve_hash(cfg), splits_hash(cfg)
    header = {"config_hash": chash, "splits_hash": shash, "base_config_hash": base_hash}
    out_splits = {**header, **splits}
    out_summary = {"task": "I-01", **header, "code_commit": _git_commit(ip.base.root),
                   "inputs": {"sheets_parquet_sha256": _sha256(ip.base.sheets_parquet),
                              "replication_splits_config_hash": rep_splits["config_hash"],
                              "d0_meta": meta is not None},
                   **summary}

    p_splits = args.out / "splits.json" if args.out else ip.splits_json
    p_summary = args.out / "splits_summary.json" if args.out else ip.results / "splits_summary.json"
    _write(p_splits, out_splits)
    _write(p_summary, out_summary)
    log.info("config %s, splits %s; wrote %s and %s", chash[:12], shash[:12], p_splits, p_summary)
    folds = summary["outer_folds"]
    log.info("outer folds: eligible polygons %d-%d per fold", *folds["n_eligible_range"])
    log.info("dev sheets: %d (%d flysch), %d targets", summary["dev_sheets"]["n_sheets"],
             summary["dev_sheets"]["n_flysch"], summary["dev_sheets"]["n_targets"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
