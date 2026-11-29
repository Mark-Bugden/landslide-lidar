"""Preflight checks of the improvement nights (task I-05; `configs/improve.json` `runner.gates`).

`run_preflight(icfg, base, ipaths, night, smoke)` runs every check (it never stops at the first problem) within the
60 s budget and returns the replication's `PreflightReport` plus the night's plan. Nothing is downloaded; only the
two weight files (133 MB) are hashed in full. The checks:

1. **base**: the replication config is the frozen one (`configs/landslide.sha256`, `base.config_hash`).
2. **freeze**: `configs/improve.sha256` equals the improve config's hash, and both files are committed (the Night 1
   freeze, I-06). A warning in smoke mode, which I-06 runs before the freeze.
3. **regression**: `results/improve/regression_r0.json` passed (GI-1) and is committed (a warning in smoke mode if
   uncommitted).
4. **plan**: the night's configurations, runs and seeds (`runner.night_plan`); Night 2's shortlist and Night 3's
   selection and final pre-registration exist and are committed (full mode). Night 3 refuses an R0 selection.
5. **splits**, **D1**, **D0**: the splits' hash; each dataset's `.npy` header (float16, C order, shape), file size and
   row count against its table and build record; D1's ids are its row numbers and its build used these splits.
6. **weights**: each network the night trains has its ImageNet file with the config's sha256.
7. **rasters**: the DTM rasters of the sheets the night scores exist with the size `sheets.parquet` records.
8. **disk**, **gpu**: the replication's machine checks (free disk and >= 7 GiB free GPU memory, with a timeout).
"""

from __future__ import annotations

import hashlib
import math
import shutil
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from landslide import preflight as PF
from landslide.config import config_hash, frozen_hash
from landslide.improve.config import IMPROVE_SHA_PATH, improve_hash, splits_hash
from landslide.improve.paths import ImprovePaths

D1_META_REQUIRED = ("id", "label", "source", "stratum", "sheet", "block", "pair_id")
D0_META_REQUIRED = ("id", "label", "source", "stratum", "sheet", "block", "pair_id")


def _rel(root: Path, p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(p).as_posix()


def commit_problem(root: Path, path: Path) -> str | None:
    """None if `path` is tracked by git with no local changes, else what is wrong."""
    if not PF.git_checkout(root):
        return "the repository root is not a git checkout"
    rel = _rel(root, path)
    rc, _ = PF._git(root, "ls-files", "--error-unmatch", "--", rel)
    if rc != 0:
        return f"{rel} is not committed"
    rc, out = PF._git(root, "status", "--porcelain", "--", rel)
    if rc != 0:
        return f"git status of {rel} failed"
    if out:
        return f"{rel} has uncommitted changes"
    return None


def _gate(c: PF._Collector, name: str, problem: str | None, smoke: bool, what: str) -> None:
    if problem is None:
        return
    (c.warn if smoke else c.fail)(name, f"{problem} ({what})")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


# ======================================================================================================================
# The checks
# ======================================================================================================================


def _check_base(c: PF._Collector, icfg: Mapping[str, Any], base: Mapping[str, Any], root: Path) -> None:
    current = config_hash(dict(base))
    sp = root / "configs" / "landslide.sha256"
    frozen = frozen_hash(sp) if sp.is_file() else None
    if frozen != current or icfg["base"]["config_hash"] != current:
        c.fail("base", f"the replication config (hash {PF._short(current)}) is not the frozen one "
                       f"({PF._short(frozen)}) named in configs/improve.json ({PF._short(icfg['base']['config_hash'])})")
    else:
        c.ok("base", f"replication config {PF._short(current)} is frozen")


def _check_freeze(c: PF._Collector, icfg: Mapping[str, Any], root: Path, smoke: bool,
                  info: dict[str, Any]) -> None:
    current = improve_hash(dict(icfg))
    info["improve_config_hash"] = current
    sp = root / "configs" / IMPROVE_SHA_PATH.name
    frozen = frozen_hash(sp) if sp.is_file() else None
    info["frozen_hash"] = frozen
    what = "the configurations, seeds and rules freeze in a commit before Night 1 (I-06)"
    if frozen is None:
        _gate(c, "freeze", f"{_rel(root, sp)} does not exist", smoke, what)
    elif frozen != current:
        _gate(c, "freeze", f"configs/improve.json (hash {PF._short(current)}) differs from {_rel(root, sp)} "
                           f"({PF._short(frozen)})", smoke, what)
    else:
        for p in (root / "configs" / "improve.json", sp):
            _gate(c, "freeze", commit_problem(root, p), smoke, what)
        if frozen == current:
            c.ok("freeze", f"improve config {PF._short(current)} equals {_rel(root, sp)}")
        rc, sha = PF._git(root, "log", "-1", "--format=%H", "--", _rel(root, sp))
        info["freeze_commit"] = sha if rc == 0 and sha else None


def _check_regression(c: PF._Collector, root: Path, smoke: bool) -> None:
    p = root / "results" / "improve" / "regression_r0.json"
    if not p.is_file():
        c.fail("regression", f"{_rel(root, p)} is missing: R0 must reproduce the replication first "
                             f"(scripts/regress_r0.py, GI-1)")
        return
    if PF._read_json(p).get("pass") is not True:
        c.fail("regression", f"{_rel(root, p)} records a failed regression test (GI-1)")
        return
    _gate(c, "regression", commit_problem(root, p), smoke, "GI-1's record must be committed")
    c.ok("regression", "R0 reproduces replication unit a_f0_s0 (GI-1)")


def _check_npy(c: PF._Collector, name: str, npy: Path, meta: Path, n_ch: int, px: int, required: tuple[str, ...],
               root: Path) -> tuple[int, ...] | None:
    import pandas as pd

    for p in (npy, meta):
        if not p.is_file() or p.stat().st_size == 0:
            c.fail(name, f"{_rel(root, p)} is missing or empty")
            return None
    shape, fortran, dtype, offset = PF.npy_header(npy)
    size = npy.stat().st_size
    bad = []
    if dtype != np.dtype(np.float16) or fortran:
        bad.append(f"dtype {dtype}{' (Fortran order)' if fortran else ''}, expected float16 in C order")
    if len(shape) != 4 or tuple(shape[1:]) != (n_ch, px, px):
        bad.append(f"shape {shape}, expected (N, {n_ch}, {px}, {px})")
    elif size != offset + math.prod(shape) * dtype.itemsize:
        bad.append(f"{size:,} bytes, the header promises {offset + math.prod(shape) * dtype.itemsize:,}")
    cols = list(pd.read_csv(meta, nrows=0).columns)
    missing = [k for k in required if k not in cols]
    if missing:
        bad.append(f"{meta.name} lacks columns {missing}")
    n_rows = len(pd.read_csv(meta, usecols=["id"]))
    if shape and shape[0] != n_rows:
        bad.append(f"{npy.name} holds {shape[0]:,} patches, {meta.name} {n_rows:,} rows")
    for b in bad:
        c.fail(name, f"{_rel(root, npy.parent)}: {b}")
    return None if bad else shape


def _check_d1(c: PF._Collector, icfg: Mapping[str, Any], base: Mapping[str, Any], ip: ImprovePaths,
              info: dict[str, Any]) -> None:
    import pandas as pd

    px = int(icfg["datasets"]["D1"]["stored_px"])
    d1 = ip.d1
    shape = _check_npy(c, "d1", d1 / "patches.npy", d1 / "meta.csv", len(base["channels"]), px, D1_META_REQUIRED,
                       ip.base.root)
    if shape is None:
        return
    bi = d1 / "build_info.json"
    if not bi.is_file():
        c.fail("d1", f"{_rel(ip.base.root, bi)} is missing (scripts/build_d1.py, I-02)")
        return
    b = PF._read_json(bi)
    bad = []
    if list(b.get("patches", {}).get("shape", [])) != list(shape):
        bad.append(f"build_info.json records shape {b.get('patches', {}).get('shape')}, the file is {list(shape)}")
    if b.get("patches", {}).get("bytes") != (d1 / "patches.npy").stat().st_size:
        bad.append("build_info.json records another patches.npy size")
    if b.get("splits_hash") != splits_hash(dict(icfg)):
        bad.append(f"D1 was built with splits {PF._short(b.get('splits_hash'))}, the config's are "
                   f"{PF._short(splits_hash(dict(icfg)))}")
    ids = pd.read_csv(d1 / "meta.csv", usecols=["id"])["id"].to_numpy()
    if not np.array_equal(ids, np.arange(len(ids))):
        bad.append("meta.csv ids are not the row numbers")
    for x in bad:
        c.fail("d1", x)
    if not bad:
        c.ok("d1", f"D1 {tuple(shape)} float16 matches meta.csv and build_info.json")
    info["d1_shape"] = list(shape)


def _check_d0(c: PF._Collector, base: Mapping[str, Any], ip: ImprovePaths) -> None:
    p = ip.base
    shape = _check_npy(c, "d0", p.patches_npy, p.meta_csv, len(base["channels"]), int(base["patch"]["px"]),
                       D0_META_REQUIRED, p.root)
    if shape is not None:
        c.ok("d0", f"D0 {tuple(shape)} float16 matches meta.csv")


def _check_splits(c: PF._Collector, icfg: Mapping[str, Any], ip: ImprovePaths) -> None:
    p = ip.splits_json
    if not p.is_file():
        c.fail("splits", f"{_rel(ip.base.root, p)} is missing (scripts/build_improve_splits.py, I-01)")
        return
    got = PF._read_json(p).get("splits_hash")
    if got != splits_hash(dict(icfg)):
        c.fail("splits", f"{_rel(ip.base.root, p)} records splits {PF._short(got)}, the config's are "
                         f"{PF._short(splits_hash(dict(icfg)))}: rebuild it")
    else:
        c.ok("splits", f"splits {PF._short(got)}")


def _check_weights(c: PF._Collector, icfg: Mapping[str, Any], base: Mapping[str, Any], ip: ImprovePaths,
                   arches: set[str], info: dict[str, Any]) -> None:
    from landslide.improve.model import weights_path

    info["weights"] = {}
    for arch in sorted(arches):
        p = weights_path(base, icfg, arch, ip.base)
        if not p.is_file():
            c.fail("weights", f"{_rel(ip.base.root, p)} is missing (scripts/fetch_weights_improve.py --arch {arch})")
            continue
        got = sha256_file(p)
        info["weights"][arch] = got
        if got != icfg["weights"][arch]["sha256"]:
            c.fail("weights", f"{_rel(ip.base.root, p)} has sha256 {PF._short(got)}, the config "
                              f"{PF._short(icfg['weights'][arch]['sha256'])}")
        else:
            c.ok("weights", f"{arch}: {p.name} sha256 as in the config")


def _check_rasters(c: PF._Collector, ip: ImprovePaths, sheets: list[str]) -> None:
    import pandas as pd
    import rasterio

    if not sheets:
        return
    sh = pd.read_parquet(ip.base.sheets_parquet, columns=["sheet", "grid_w", "grid_h"])
    grid = {str(r.sheet): (int(r.grid_h), int(r.grid_w)) for r in sh.itertuples()}
    bad = []
    for s in sheets:
        p = ip.base.dtm(s)
        if not p.is_file() or s not in grid:
            bad.append(f"{_rel(ip.base.root, p)} is missing" if s in grid else f"{s} is not in sheets.parquet")
            continue
        with rasterio.open(p) as src:
            if (src.height, src.width) != grid[s]:
                bad.append(f"{_rel(ip.base.root, p)} is {src.height} x {src.width} px, sheets.parquet says "
                           f"{grid[s][0]} x {grid[s][1]}")
    for b in bad[:5]:
        c.fail("rasters", b)
    if not bad:
        c.ok("rasters", f"DTM rasters of the {len(sheets)} sheet(s) to score match sheets.parquet")


def run_preflight(icfg: Mapping[str, Any], base: Mapping[str, Any], ipaths: ImprovePaths, night: int, smoke: bool,
                  *, gpu_probe: Callable[[], PF.GpuInfo] | None = None, disk_usage: Callable[[Path], Any] | None = None,
                  clock: Callable[[], float] | None = None, t_start: float | None = None) -> tuple[PF.PreflightReport,
                                                                                                    Any]:
    """Every check of the module docstring. Returns (report, the night's plan or None if it could not be made)."""
    from landslide.improve.config import resolve
    from landslide.improve.runner import PlanError, night_plan

    clock = clock or time.monotonic
    t0 = clock() if t_start is None else t_start
    root = ipaths.base.root
    c = PF._Collector(root)
    info: dict[str, Any] = {"night": night, "smoke": smoke}
    with c.guard("base"):
        _check_base(c, icfg, base, root)
    with c.guard("freeze"):
        _check_freeze(c, icfg, root, smoke, info)
    with c.guard("regression"):
        _check_regression(c, root, smoke)
    plan = None
    with c.guard("plan"):
        try:
            plan = night_plan(icfg, night, smoke, ipaths)
        except PlanError as e:
            c.fail("plan", str(e))
        else:
            for p in plan.gate_files:
                _gate(c, "plan", commit_problem(root, p), smoke, f"Night {night} needs it committed")
            c.ok("plan", plan.describe())
            info["plan"] = plan.to_dict()
    with c.guard("splits"):
        _check_splits(c, icfg, ipaths)
    with c.guard("d1"):
        _check_d1(c, icfg, base, ipaths, info)
    if plan is not None:
        recipes = [resolve(dict(icfg), k) for k in plan.configurations]
        if any(r["dataset"] == "D0" for r in recipes):
            with c.guard("d0"):
                _check_d0(c, base, ipaths)
        with c.guard("rasters"):
            _check_rasters(c, ipaths, plan.scored_sheets)
    with c.guard("disk"):
        PF._check_disk(c, base, ipaths.base, disk_usage or shutil.disk_usage, info)
    timeout = max(PF._MIN_PROBE_TIMEOUT_S, PF.TIME_BUDGET_S - PF._PROBE_MARGIN_S - 5.0 - (clock() - t0))
    torch_ok = PF._check_gpu(c, gpu_probe or PF.probe_gpu, timeout, info, PF.min_free_gpu_gib(base))
    if plan is not None:
        if torch_ok:
            with c.guard("weights"):
                _check_weights(c, icfg, base, ipaths, {r["arch"] for r in recipes}, info)
        else:
            c.fail("weights", "not checked: torch did not load")
    seconds = clock() - t0
    if seconds > PF.TIME_BUDGET_S:
        c.warn("time", f"the preflight took {seconds:.0f} s, more than the {PF.TIME_BUDGET_S:.0f} s budget")
    return PF.PreflightReport(checks=c.checks, seconds=seconds, info=info), plan
