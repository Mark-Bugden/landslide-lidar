"""Verify dataset D1 (task I-02): the replication's dataset checks generalised to D1, plus D1's own
(`landslide.improve.dataset.verify_d1`): shape and size, every value finite and within float16 and channel bounds,
meta columns, ids, labels and pairs, meta = samples row by row, the storage order by outer fold, no row on a reserved
sheet, the patch rule on the stored square, a seeded sample re-extracted bit-identically with its centre crop equal
to the replication's 150 px patch, and the recorded sha256 sums.

Writes `results/improve/d1_verify.json` (tracked; check names and messages only). Exit code 1 if any check fails.

    uv run python scripts/verify_d1.py [--n-check 200] [--no-full-hash]
"""

from __future__ import annotations

import argparse
import json
import sys

import geopandas as gpd
import pandas as pd

from landslide import patches as P
from landslide.config import load_config
from landslide.improve import dataset as D
from landslide.improve.config import improve_hash, load_improve_config
from landslide.improve.paths import ImprovePaths
from landslide.logs import get_logger, setup_logging
from landslide.sampling import grid_of_sheet
from landslide.sheets import grid_origin

log = get_logger("verify_d1")


def main(argv: list[str] | None = None) -> int:
    ip = ImprovePaths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-check", type=int, default=200, help="seeded rows to re-extract (plus the first and last)")
    ap.add_argument("--no-full-hash", action="store_true", help="skip the sha256 of patches.npy")
    args = ap.parse_args(argv)
    setup_logging(ip.logs / "verify_d1.log")

    icfg, base = load_improve_config(), load_config()
    cfg_store = D.stored_config(base, icfg)
    d1 = ip.d1
    splits = json.loads(ip.splits_json.read_text(encoding="utf-8"))
    sheet_fold = D.sheet_folds(splits)
    sheets = gpd.read_parquet(ip.base.sheets_parquet)
    samples = pd.read_parquet(d1 / "samples.parquet")
    info_path = d1 / P.BUILD_INFO_NAME
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else None
    sh = sheets.set_index("sheet")
    sources = {s: P.SheetSource(sheet=s, dtm_path=ip.base.raw / str(sh.loc[s, "dtm_path"]),
                                susc_path=ip.base.susceptibility(s),
                                grid=grid_of_sheet(sh.loc[s], float(base["dtm"]["cell_m"]), grid_origin(base)))
               for s in sorted(set(samples["sheet"]))}
    checks = D.verify_d1(cfg_store, base, d1 / "patches.npy", d1 / "meta.csv", sheets, sources, sheet_fold,
                         samples=samples, build_info=info, n_check=args.n_check, full_hash=not args.no_full_hash)
    for c in checks:
        log.info(c.line())
    if info is None:
        checks.append(P.Check("build_info", False, f"{P.BUILD_INFO_NAME} is missing (the build did not finish)"))
    bad = P.failures(checks)
    P.dump_json({"task": "I-02", "improve_config_hash": improve_hash(icfg),
                 "build_improve_config_hash": info.get("improve_config_hash") if info else None,
                 "passed": not bad, "checks": [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in checks]},
                ip.results / "d1_verify.json")
    log.info("%d checks, %d failed", len(checks), len(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
