"""Build dataset D1 (task I-02; `configs/improve.json` `datasets.D1`; method in `landslide.improve.dataset`).

Two stages, CPU only:
1. **Samples.** The replication's sampling with D1's switches: the patch rule and validity on the stored 166 px
   square, slope means over the 150 px centre, every feasible polygon, background = matched positives. Every rule is
   re-checked on the final table (`sampling.check_samples` on the stored square; `sampling.recheck_windows` re-reads
   every 150 px window and its slope). Rows are then put in storage order (by outer fold, random within a fold).
2. **Patches.** The stored patches into `patches.npy` (float16, (N, 7, 166, 166)), `meta.csv` with the centre crops'
   statistics, and `build_info.json` (written last).

Reads (never rebuilds) `data/derived/` (sheets, polygons), the DMR 5G rasters in place, the ZABAGED and susceptibility
caches, and `data/improve/splits.json`. Writes `data/improve/D1/{samples.parquet, patches.npy, meta.csv,
build_info.json}` (gitignored) and the tracked aggregate summaries `results/improve/d1_sampling_summary.json` and
`results/improve/d1_dataset_summary.json` (counts only, no coordinates). Check the result with
`scripts/verify_d1.py`.

    uv run python scripts/build_d1.py [--check-determinism] [--skip-samples] [--workers N]
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from landslide import patches as P
from landslide import sampling as S
from landslide.channels import DEFAULT_WORKERS
from landslide.config import config_hash, frozen_hash, load_config
from landslide.dtm import read_dtm
from landslide.improve import dataset as D
from landslide.improve.config import improve_hash, load_improve_config, splits_hash
from landslide.improve.paths import ImprovePaths
from landslide.logs import get_logger, setup_logging
from landslide.sheets import grid_origin

log = get_logger("build_d1")
DISK_MARGIN_BYTES = 2 << 30


def _git_commit(root: Path) -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=root).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_inputs(base: dict[str, Any], ip: ImprovePaths) -> tuple[S.Inputs, gpd.GeoDataFrame]:
    paths = ip.base
    sheets = gpd.read_parquet(paths.sheets_parquet)
    polygons = gpd.read_parquet(paths.polygons_parquet)
    for df, name in ((sheets, "sheets"), (polygons, "polygons")):
        if df.crs is None or df.crs.to_epsg() != 5514:
            raise ValueError(f"{name}.parquet: expected EPSG:5514, got {df.crs}")
    zab = S.load_zabaged(base, paths)
    dtm_path = dict(zip(sheets["sheet"], sheets["dtm_path"]))
    inputs = S.Inputs(sheets=sheets, polygons=polygons, zabaged=zab,
                      read_dtm=lambda s: read_dtm(paths.raw / dtm_path[s], base))
    return inputs, sheets


def sheet_sources(base: dict[str, Any], ip: ImprovePaths, sheets: pd.DataFrame,
                  sheet_ids: set[str]) -> dict[str, P.SheetSource]:
    sh = sheets.set_index("sheet")
    cell = float(base["dtm"]["cell_m"])
    out = {s: P.SheetSource(sheet=s, dtm_path=ip.base.raw / str(sh.loc[s, "dtm_path"]),
                            susc_path=ip.base.susceptibility(s),
                            grid=S.grid_of_sheet(sh.loc[s], cell, grid_origin(base))) for s in sorted(sheet_ids)}
    absent = [str(p) for src in out.values() for p in (src.dtm_path, src.susc_path) if not p.is_file()]
    if absent:
        raise FileNotFoundError(f"{len(absent)} rasters missing, e.g. {absent[:3]}")
    return out


def build_samples_stage(base: dict, icfg: dict, ip: ImprovePaths, inputs: S.Inputs, splits: dict[str, Any],
                        check_determinism: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    cfg_store = D.stored_config(base, icfg)
    half = int(base["patch"]["px"]) // 2
    t0 = time.perf_counter()

    def once() -> S.SamplingResult:
        return D.sample_rows(cfg_store, inputs, slope_half_px=half, select="all", background="positives",
                             show_progress=True)

    res = once()
    log.info("sampling done in %.1f s", time.perf_counter() - t0)
    checks = S.check_samples(cfg_store, res.samples, inputs, recheck_dtm=False)
    checks.update(S.recheck_windows(base, res.samples, inputs))      # 150 px windows: validity and slope means
    log.info("checks passed: %s", checks)
    determinism = None
    if check_determinism:
        res2 = once()
        pd.testing.assert_frame_equal(res.samples, res2.samples, check_exact=True)
        if json.dumps(res.summary, sort_keys=True) != json.dumps(res2.summary, sort_keys=True):
            raise AssertionError("the summaries of two builds differ")
        determinism = {"rebuilt": True, "samples_identical": True, "summary_identical": True}
        log.info("determinism: second build identical")
        del res2
    samples = D.storage_order(res.samples, splits, icfg)
    sheet_fold = D.sheet_folds(splits)
    summary = {**res.summary, "checks": checks, "determinism": determinism,
               "storage_order": {str(k): int(v) for k, v in
                                 samples["sheet"].map(sheet_fold).value_counts().sort_index().items()}}
    return samples, summary


def main(argv: list[str] | None = None) -> int:
    ip = ImprovePaths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-determinism", action="store_true", help="sample twice and require identical output")
    ap.add_argument("--skip-samples", action="store_true",
                    help="reuse data/improve/D1/samples.parquet (its recorded hashes must match)")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="threads per sheet for the patches")
    args = ap.parse_args(argv)
    setup_logging(ip.logs / "build_d1.log")

    icfg, base = load_improve_config(), load_config()
    base_hash, ihash = config_hash(base), improve_hash(icfg)
    if base_hash != icfg["base"]["config_hash"] or base_hash != frozen_hash():
        log.error("the replication config hash %s is not improve.json's base or the frozen hash", base_hash)
        return 2
    splits = json.loads(ip.splits_json.read_text(encoding="utf-8"))
    if splits["splits_hash"] != splits_hash(icfg):
        log.error("data/improve/splits.json is stale (splits hash %s, config %s): rebuild it",
                  splits["splits_hash"][:12], splits_hash(icfg)[:12])
        return 2
    sheet_fold = D.sheet_folds(splits)
    out_dir = ip.d1
    out_dir.mkdir(parents=True, exist_ok=True)
    commit = _git_commit(ip.base.root)
    log.info("build_d1: improve config %s, base %s, commit %s -> %s", ihash[:12], base_hash[:12], commit, out_dir)
    t0 = time.perf_counter()

    inputs, sheets = load_inputs(base, ip)
    samples_path = out_dir / "samples.parquet"
    samp_summary_path = ip.results / "d1_sampling_summary.json"
    if args.skip_samples:
        prev = json.loads(samp_summary_path.read_text(encoding="utf-8"))
        if (prev.get("improve_config_hash"), prev.get("splits_hash")) != (ihash, splits["splits_hash"]):
            log.error("samples.parquet was built under other hashes; rebuild without --skip-samples")
            return 2
        samples = pd.read_parquet(samples_path)
        log.info("reusing %s (%d rows)", samples_path, len(samples))
    else:
        samples, summary = build_samples_stage(base, icfg, ip, inputs, splits, args.check_determinism)
        samples.to_parquet(samples_path, index=False)
        P.dump_json({"task": "I-02", "improve_config_hash": ihash, "base_config_hash": base_hash,
                     "splits_hash": splits["splits_hash"], "git_commit": commit, **summary}, samp_summary_path)
        log.info("wrote %s (%d rows) and %s", samples_path, len(samples), samp_summary_path)

    # ---- patches ----
    cfg_store = D.stored_config(base, icfg)
    px = int(base["patch"]["px"])
    pp = P.patch_params(cfg_store)
    N = len(samples)
    shape = (N, *pp.shape)
    need = D.disk_bytes(N, cfg_store)
    free = shutil.disk_usage(out_dir).free
    if free < need + DISK_MARGIN_BYTES:
        log.error("not enough free disk: %.2f GB free, %.2f GB needed", free / 1e9, (need + DISK_MARGIN_BYTES) / 1e9)
        return 2
    sources = sheet_sources(base, ip, sheets, set(samples["sheet"].astype(str)))
    log.info("%d samples on %d sheets -> patches %s float16 (%.2f GB)", N, len(sources), shape, need / 1e9)

    def open_window(sheet: str, rows: np.ndarray, cols: np.ndarray) -> P.SheetWindow:
        return P.read_sheet_window(sources[sheet], rows, cols, cfg_store)

    npy, tmp = out_dir / "patches.npy", out_dir / "patches.npy.part"
    (out_dir / P.BUILD_INFO_NAME).unlink(missing_ok=True)
    t1 = time.perf_counter()
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=P.PATCH_DTYPE, shape=shape)
    try:
        ext = D.extract_d1(cfg_store, px, samples, open_window, mm, workers=args.workers, show_progress=True)
        mm.flush()
    except BaseException:
        del mm
        gc.collect()
        tmp.unlink(missing_ok=True)
        raise
    del mm
    gc.collect()
    tmp.replace(npy)
    t_extract = time.perf_counter() - t1
    log.info("extracted %d patches in %.1f s; max |centre slope_mean - stored| = %.3g deg", N, t_extract,
             ext.info["max_slope_mean_diff_deg"])

    meta = P.build_meta(samples, ext.stats)
    meta_path = out_dir / "meta.csv"
    P.write_meta(meta, meta_path)
    pd.testing.assert_frame_equal(P.read_meta(meta_path), meta, check_dtype=False, check_exact=True)
    P.dump_json({"task": "I-02", "improve_config_hash": ihash, "git_commit": commit,
                 **D.summarise_d1(meta, cfg_store, sheet_fold)}, ip.results / "d1_dataset_summary.json")
    _, _, _, offset = P.npy_header(npy)
    info = {
        "improve_config_hash": ihash, "base_config_hash": base_hash, "splits_hash": splits["splits_hash"],
        "git_commit": commit, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "samples": {"file": samples_path.name, "rows": N, "sha256": P.sha256_file(samples_path)},
        "patches": {"file": npy.name, "shape": list(shape), "dtype": str(P.PATCH_DTYPE), "header_bytes": offset,
                    "bytes": npy.stat().st_size, "sha256": P.sha256_file(npy)},
        "meta": {"file": meta_path.name, "rows": len(meta), "columns": list(P.META_COLUMNS),
                 "bytes": meta_path.stat().st_size, "sha256": P.sha256_file(meta_path)},
        "extraction": ext.info, "workers": args.workers,
        "seconds": {"extraction": round(t_extract, 1), "total": round(time.perf_counter() - t0, 1)},
    }
    P.dump_json(info, out_dir / P.BUILD_INFO_NAME)
    log.info("wrote %s (%.2f GB), meta.csv, build_info.json and d1_dataset_summary.json in %.1f s total", npy,
             npy.stat().st_size / 1e9, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
