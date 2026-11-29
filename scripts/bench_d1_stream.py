"""Measure how fast D1 streams from disk (task I-02; I-06 uses it for the night estimates). CPU and disk only.

Reads `--batches` batches of outer fold 0's training rows (every fold but 0, minus its inner-validation blocks) in
the loader's order (`configs/improve.json` `loader`, seed 0) and reports rows/s and MB/s. `--compare-rows` also reads
the same number of rows one by one in random order, for comparison. Read more than the free RAM (about 10 GB, the
default) so the operating system's file cache can't flatter the result.

    uv run python scripts/bench_d1_stream.py [--batches 400]
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from landslide import patches as P
from landslide.improve import stream as ST
from landslide.improve.config import load_improve_config
from landslide.improve.paths import ImprovePaths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batches", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--compare-rows", action="store_true")
    args = ap.parse_args(argv)
    ip = ImprovePaths()
    icfg = load_improve_config()
    chunk, buf, pre = ST.loader_params(icfg)
    splits = json.loads(ip.splits_json.read_text(encoding="utf-8"))
    meta = P.read_meta(ip.d1 / "meta.csv")
    test = set(splits["outer_folds"]["0"]["blocks"]) | set(splits["inner_val"]["outer_0"])
    rows = np.flatnonzero(~meta["block"].isin(test).to_numpy())
    seq = ST.epoch_sequence(rows, chunk, buf, np.random.default_rng(0))
    bt = ST.batches(seq, args.batch_size)[:args.batches]
    row_mb = int(np.prod(np.load(ip.d1 / "patches.npy", mmap_mode="r").shape[1:])) * 2 / 1e6
    t0 = time.perf_counter()
    n = 0
    with ST.PrefetchReader(ip.d1 / "patches.npy", bt, chunk, pre) as rd:
        for r, _ in rd:
            n += len(r)
        read = rd.chunks_read
    dt = time.perf_counter() - t0
    print(f"loader: {n:,} rows of {len(rows):,} training rows in {dt:.1f} s = {n / dt:,.0f} rows/s "
          f"({n * row_mb / dt:,.0f} MB/s useful, {read * chunk * row_mb / dt:,.0f} MB/s read)")
    if args.compare_rows:
        pick = np.random.default_rng(1).choice(rows, size=n, replace=False)
        mm = np.load(ip.d1 / "patches.npy", mmap_mode="r")
        t0 = time.perf_counter()
        for i in pick:
            np.array(mm[i])
        dt = time.perf_counter() - t0
        print(f"row by row: {n:,} rows in {dt:.1f} s = {n / dt:,.0f} rows/s ({n * row_mb / dt:,.0f} MB/s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
