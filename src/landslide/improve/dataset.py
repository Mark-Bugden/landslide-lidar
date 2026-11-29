"""Dataset D1 (task I-02; `configs/improve.json` `datasets.D1`): every feasible positive, 1:1 slope-matched negatives
and as many background patches, stored as 166 px patches so translated 150 px crops stay inside real data.

**Sampling** reuses the replication's building blocks (`landslide.sampling`) step for step. `sample_rows` is
`sampling.build_samples` with three switches:
- `slope_half_px`: slope means (and so the matching bins) over a centre square smaller than the stored one;
- `select="all"`: every feasible polygon is taken, instead of water-filling up to a per-sheet cap;
- `background="positives"`: as many background patches as matched positives (the first ones of the replication's
  background draw order).
With the replication's values it equals `build_samples` exactly (`tests/test_improve_dataset.py`). The patch rule
and validity follow the config passed in, which for D1 is `stored_config`: the replication config with a 166 px
(332 m) patch.

**Storage.** Rows are sorted by outer fold, and randomly within a fold (`storage_order`), so a run reads only its own
folds and consecutive rows are a random sample. `patches[i]` holds the seven channels of the stored square at corner
(row, col), as float16; `meta.csv` has the replication's columns (`landslide.patches.META_COLUMNS`) with the
statistics of the 150 px centre crop, so they mean what they mean in D0.

**Crops.** `crop` takes a window of the stored patch and re-planes detr over it (`landslide.channels.detrend`):
detr of the stored square minus its plane over the crop equals the elevation minus the crop's own plane, because
least squares reproduces planes. The centre crop therefore equals the 150 px patch the replication would extract at
the same corner (checked on real patches by `verify_d1`).
"""

from __future__ import annotations

import copy
import dataclasses
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shapely

from landslide import patches as P
from landslide import sampling as S
from landslide.channels import WINDOW_CHANNEL, channel_params, detrend, patch_channels
from landslide.dtm import extract_block
from landslide.features import STAT_COLUMNS, patch_stats
from landslide.geo import repair
from landslide.logs import get_logger, progress

log = get_logger("improve.dataset")

#: Stands in for "no cap" where the replication's code reads a budget (`sampling.max_pos`, `max_neg`).
NO_CAP = 10**9


# ======================================================================================================================
# Configs and crops
# ======================================================================================================================


def stored_config(base: Mapping[str, Any], icfg: Mapping[str, Any]) -> dict[str, Any]:
    """The replication config with D1's stored patch (`datasets.D1.stored_px`) and no positive or negative budget.

    In memory only: it drives the patch rule, the validity screen and the extraction of the stored square. It is
    never written as a config, and the replication config file is never changed.
    """
    px = int(icfg["datasets"]["D1"]["stored_px"])
    base_px = int(base["patch"]["px"])
    if px < base_px or (px - base_px) % 2:
        raise ValueError(f"stored_px {px} must be >= patch.px {base_px} and differ from it by an even number")
    cfg = copy.deepcopy(dict(base))
    cfg["patch"]["px"] = px
    cfg["patch"]["size_m"] = px * float(base["dtm"]["cell_m"])
    cfg["sampling"]["max_pos"] = NO_CAP
    cfg["sampling"]["max_neg"] = NO_CAP
    return cfg


def crop(ch: np.ndarray, off_r: int, off_c: int, px: int, names: Sequence[str]) -> np.ndarray:
    """The px x px window of channels `ch` (n, H, W) starting at (off_r, off_c), in float64, with the window channel
    (detr) re-planed over the window."""
    n, H, W = ch.shape
    if not (0 <= off_r <= H - px and 0 <= off_c <= W - px):
        raise ValueError(f"crop ({off_r}, {off_c}) of size {px} leaves the {H} x {W} patch")
    out = np.asarray(ch[:, off_r:off_r + px, off_c:off_c + px], dtype=np.float64).copy()
    k = list(names).index(WINDOW_CHANNEL)
    out[k] = detrend(out[k])
    return out


def centre_offset(stored_px: int, px: int) -> int:
    return (stored_px - px) // 2


# ======================================================================================================================
# Sampling
# ======================================================================================================================


def sample_rows(cfg: Mapping[str, Any], inputs: S.Inputs, *, slope_half_px: int | None = None,
                select: str = "waterfill", background: str = "config",
                show_progress: bool = False) -> S.SamplingResult:
    """`sampling.build_samples` with the switches of the module docstring. Deterministic: every random step draws
    from the replication's registered streams."""
    if select not in ("waterfill", "all"):
        raise ValueError(f"select must be 'waterfill' or 'all', got {select!r}")
    if background not in ("config", "positives"):
        raise ValueError(f"background must be 'config' or 'positives', got {background!r}")
    p = S.sampling_params(cfg)
    half = p.half_px if slope_half_px is None else int(slope_half_px)
    if not 0 < half <= p.half_px:
        raise ValueError(f"slope_half_px {half} must be in (0, {p.half_px}]")
    sheets = inputs.sheets.sort_values("sheet", kind="stable").reset_index(drop=True)
    stage1 = sheets.loc[sheets["is_stage1"].astype(bool)].reset_index(drop=True)
    stage2 = sheets.loc[sheets["is_stage2"].astype(bool)]
    attrs = S._sheet_table(sheets)
    s2d = S.stage2_dilated(list(stage2["geometry"]), p.half_m)
    polys_all = inputs.polygons.sort_values("objectid", kind="stable").reset_index(drop=True)
    st1_set = set(stage1["sheet"])
    elig = polys_all.loc[polys_all["eligible"].astype(bool) & polys_all["sheet"].isin(st1_set)].copy()
    elig["geom"] = repair(elig["geometry"].to_numpy())
    bar = (lambda it, **kw: progress(it, **kw)) if show_progress else (lambda it, **kw: it)
    log.info("sampling: %d stage-1 sheets, %d stage-2 sheets, %d eligible stage-1 polygons; patch %d px, slope "
             "over %d px, select %s, background %s", len(stage1), len(stage2), len(elig), p.patch_px, 2 * half,
             select, background)

    # ---- pass 1: positive feasibility and points (geometry only) ----
    geoms: dict[str, S.SheetGeometry] = {}
    prows: list[dict[str, Any]] = []
    ppts: list[dict[str, Any]] = []
    by_sheet = {s: g for s, g in elig.groupby("sheet", sort=True)}
    for row in bar(list(stage1.itertuples(index=False)), desc="pass 1 (positives)", unit="sheet"):
        sg = S.sheet_geometry(row.sheet, row.geometry, S.grid_of_sheet(row, p.cell_m, p.grid_origin), s2d, p)
        geoms[row.sheet] = sg
        g = by_sheet.get(row.sheet)
        if g is None:
            continue
        a, b = S.positive_points_sheet(cfg, p, sg, g.sort_values("objectid", kind="stable"))
        prows += a
        ppts += b
    poly = pd.DataFrame(prows, columns=["sheet", "objectid", "n_feasible", "k_target", "k"])
    poly = poly.sort_values(["sheet", "objectid"], kind="stable").reset_index(drop=True)
    pts = pd.DataFrame(ppts, columns=["sheet", "objectid", "point", "row", "col"])
    if len(poly) != len(elig):
        raise AssertionError("pass 1 lost polygons")

    # ---- selection: water-filling (the replication) or every feasible polygon ----
    sheet_pool = {s: ("flysch" if f else "nonflysch") for s, f in zip(stage1["sheet"], stage1["flysch"].astype(bool))}
    if select == "waterfill":
        pool_of_poly = poly["sheet"].map(sheet_pool)
        n_elig = {"flysch": int((pool_of_poly == "flysch").sum()),
                  "nonflysch": int((pool_of_poly == "nonflysch").sum())}
        taken, fills = S.waterfill(cfg, p, poly, sheet_pool, n_elig)
    else:
        taken, fills = poly["k"].to_numpy() >= 1, {}
    poly["taken"] = taken
    sel = poly.loc[poly["taken"], ["sheet", "objectid"]]
    pos = pts.merge(sel, on=["sheet", "objectid"], how="inner").sort_values(["sheet", "objectid", "point"],
                                                                            kind="stable").reset_index(drop=True)

    # ---- pass 2: validity of the positives, negative candidates (one sheet DTM at a time) ----
    rules = S.exclusion_rules(p, polys_all, inputs.zabaged)
    look = S.prepare_lookalikes(inputs.zabaged, sheets, p)
    log.info("pass 1: %d infeasible of %d polygons; caps %s; %d positives selected",
             int((poly["n_feasible"] == 0).sum()), len(poly), {k: f.cap for k, f in fills.items()} or "none",
             len(pos))
    area_by_sheet = {s: g for s, g in look.areas.groupby("sheet", sort=True)}
    cut_by_sheet = {s: g for s, g in look.cut.groupby("sheet", sort=True)}
    pos_by_sheet = {s: g.index.to_numpy() for s, g in pos.groupby("sheet", sort=True)}
    pos_valid = np.zeros(len(pos), dtype=bool)
    pos_slope = np.full(len(pos), np.nan)
    counts: Counter = Counter()
    cands = []
    for row in bar(list(stage1.itertuples(index=False)), desc="pass 2 (DTM)", unit="sheet"):
        sg = geoms[row.sheet]
        dtm = inputs.read_dtm(row.sheet)
        if not S.CornerGrid.from_transform(dtm.transform, *dtm.shape, origin=p.grid_origin).same_lattice(sg.grid):
            raise AssertionError(f"{row.sheet}: the raster grid differs from sheets.parquet")
        sr = S.sheet_raster(dtm.z, cfg)
        del dtm
        ip = pos_by_sheet.get(row.sheet)
        if ip is not None:
            r, c = pos["row"].to_numpy()[ip], pos["col"].to_numpy()[ip]
            v = sr.context_valid(r, c, p.context_half_px)
            pos_valid[ip] = v
            pos_slope[ip[v]] = sr.slope_mean(r[v], c[v], half)
        rr, cc = S.random_grid(sg.grid, p, S.sheet_rng(cfg, p.seed, "negative_jitter", row.sheet))
        ok = S.candidate_filter(sg, sr, rules, p, rr, cc, counts, prefix="random:")
        rnd = pd.DataFrame({"row": rr[ok], "col": cc[ok], "source": S.RANDOM, "source_layer": -1,
                            "source_objectid": -1})
        la = S.lookalike_candidates_sheet(cfg, p, sg, sr, rules,
                                          area_by_sheet.get(row.sheet, look.areas.iloc[0:0]),
                                          cut_by_sheet.get(row.sheet, look.cut.iloc[0:0]), counts)
        cs = pd.concat([rnd, la], ignore_index=True)
        if len(cs):
            cs["slope_mean"] = sr.slope_mean(cs["row"].to_numpy(), cs["col"].to_numpy(), half)
            cs["sheet"] = row.sheet
            cands.append(cs)
        del sr
    cand = (pd.concat(cands, ignore_index=True) if cands else
            pd.DataFrame(columns=["row", "col", "source", "source_layer", "source_objectid", "slope_mean", "sheet"]))
    pos["valid"] = pos_valid
    pos["slope_mean"] = pos_slope
    if pos.loc[pos["valid"], "slope_mean"].isna().any() or cand["slope_mean"].isna().any():
        raise AssertionError("a fully valid patch has a NaN slope mean")

    # ---- matching ----
    kept = pos.loc[pos["valid"]].reset_index(drop=True)
    kept["slope_bin"] = S.slope_bins(kept["slope_mean"].to_numpy(), p.slope_bin_deg)
    for k in ("block", "stratum"):
        kept[k] = kept["sheet"].map(attrs[k])
    cand["slope_bin"] = S.slope_bins(cand["slope_mean"].to_numpy(), p.slope_bin_deg)
    for k in ("block", "stratum"):
        cand[k] = cand["sheet"].map(attrs[k])
    cand["cls"] = cand["source"]
    gi = np.zeros(len(cand), dtype=np.int64)
    gj = np.zeros(len(cand), dtype=np.int64)
    for s, g in cand.groupby("sheet", sort=False):
        gi[g.index], gj[g.index] = geoms[s].grid.global_ij(g["row"].to_numpy(), g["col"].to_numpy())
    cand["gi"], cand["gj"] = gi, gj
    log.info("pass 2: %d of %d positives fail validity; %d candidates (%s)", int((~pos["valid"]).sum()), len(pos),
             len(cand), dict(sorted(Counter(cand["source"]).items())))
    pm = p
    if background == "positives":
        # The background is drawn after every match, in a fixed order, stopping at background_n. Drawing up to the
        # number of kept positives and keeping the first (matched positives) is the draw with that target.
        pm = dataclasses.replace(p, background_n=len(kept))
    m = S.match(cfg, pm, kept, cand)
    if background == "positives":
        n_matched = int((m.neg >= 0).sum())
        m = dataclasses.replace(m, background=m.background[:n_matched])
        pm = dataclasses.replace(p, background_n=n_matched)
    log.info("matching: %d of %d positives matched (look-alikes %d, quota %d); background %d",
             int((m.neg >= 0).sum()), len(kept), int((cand["cls"].to_numpy()[m.neg[m.neg >= 0]] != S.RANDOM).sum()),
             m.lookalike_quota, len(m.background))

    samples = S.assemble(p, kept, cand, m, geoms, attrs)
    summary = S.summarise(pm, poly, pos, kept, cand, m, fills, counts, samples, look, attrs)
    summary["selection"] = {"rule": select, "slope_window_px": 2 * half, "patch_px": p.patch_px,
                            "background_rule": background}
    return S.SamplingResult(samples=samples, summary=summary, polygons=poly, positives=pos, candidates=cand, match=m)


def canonical_order(samples: pd.DataFrame) -> np.ndarray:
    """Row indices that put samples in `sampling.assemble`'s order: pairs by pair_id (positive, then negative), then
    the background by (sheet, row, col). Makes `storage_order` independent of the order it is given."""
    pid = samples["pair_id"].to_numpy()
    kind = np.where(pid < 0, 2, np.where(samples["label"].to_numpy() == 1, 0, 1))
    pid = np.where(pid < 0, np.iinfo(np.int64).max, pid)
    return np.lexsort((samples["col"].to_numpy(), samples["row"].to_numpy(), samples["sheet"].to_numpy(dtype=str),
                       kind, pid))


def inner_val_key(splits: Mapping[str, Any]) -> dict[str, int]:
    """Block -> a bit mask of the runs whose inner validation holds it (runs in sorted name order)."""
    runs = sorted(splits["inner_val"])
    key: dict[str, int] = {b: 0 for b in splits["blocks"]}
    for i, run in enumerate(runs):
        for b in splits["inner_val"][run]:
            key[b] |= 1 << i
    return key


def storage_order(samples: pd.DataFrame, splits: Mapping[str, Any], icfg: Mapping[str, Any]) -> pd.DataFrame:
    """The samples in D1's storage order (`datasets.D1.order`), with `id` renumbered to the new row numbers.

    Within each outer fold, rows are permuted at random, then stably grouped by `inner_val_key` of their block: each
    run's inner-validation rows lie in a few contiguous stretches, which its training reads skip.
    """
    o = icfg["datasets"]["D1"]["order"]
    sheet_fold = sheet_folds(splits)
    fold = samples["sheet"].map(sheet_fold)
    if fold.isna().any():
        raise ValueError(f"samples on sheets without an outer fold: {sorted(set(samples.loc[fold.isna(), 'sheet']))[:5]}")
    key = samples["block"].map(inner_val_key(splits))
    if key.isna().any():
        raise ValueError("samples on blocks missing from splits.json")
    base = canonical_order(samples)
    fold = fold.astype(np.int64).to_numpy()[base]
    key = key.astype(np.int64).to_numpy()[base]
    parts = []
    for k in np.unique(fold):
        idx = np.flatnonzero(fold == k)                      # in the canonical (assemble) order
        rng = np.random.default_rng(np.random.SeedSequence([int(o["seed"]), int(o["stream"]), int(k)]))
        idx = idx[rng.permutation(idx.size)]
        parts.append(idx[np.argsort(key[idx], kind="stable")])
    out = samples.iloc[base[np.concatenate(parts)]].reset_index(drop=True)
    out["id"] = np.arange(len(out), dtype=np.int64)
    return out


# ======================================================================================================================
# Extraction
# ======================================================================================================================


def extract_patch(z: np.ndarray, susc: np.ndarray, r: int, c: int, cfg_store: Mapping[str, Any],
                  px: int) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """The stored channels (float64, (7, S, S)), the centre crop (float64, (7, px, px), detr re-planed) and the
    centre crop's D19 statistics at corner (r, c) of the window `z`."""
    names = channel_params(dict(cfg_store)).names
    ch = patch_channels(z, r, c, dict(cfg_store))
    if not np.isfinite(ch).all():
        bad = [n for n, a in zip(names, ch) if not np.isfinite(a).all()]
        raise P.PatchError(f"patch at corner ({r}, {c}) has NaN or inf in {bad}: its context is not fully valid")
    off = centre_offset(ch.shape[-1], px)
    cen = crop(ch, off, off, px, names)
    h = px // 2
    if r - h < 0 or c - h < 0 or r + h > susc.shape[0] or c + h > susc.shape[1]:
        raise P.PatchError(f"patch at corner ({r}, {c}) leaves the susceptibility window {susc.shape}")
    z_ring = extract_block(np.asarray(z), r - h - 1, c - h - 1, r + h + 1, c + h + 1)
    stats = patch_stats(cen, names, z_ring, susc[r - h:r + h, c - h:c + h])
    return ch, cen, stats


def extract_d1(cfg_store: Mapping[str, Any], px: int, samples: pd.DataFrame,
               open_window: Callable[[str, np.ndarray, np.ndarray], P.SheetWindow], out: np.ndarray,
               workers: int = 1, show_progress: bool = False) -> P.Extraction:
    """Fill `out[i]` (float16, (N, 7, S, S)) with the stored patch of samples row i, sheet by sheet, and return the
    centre crops' statistics. Asserts every stored patch NaN-free and within the float16 range, and the centre
    crop's slope mean equal to the samples' `slope_mean` (the matching value) within `patches.SLOPE_MEAN_TOL`."""
    P.check_samples_table(samples)
    pp = P.patch_params(dict(cfg_store))
    N = len(samples)
    if tuple(out.shape) != (N, *pp.shape) or out.dtype != P.PATCH_DTYPE:
        raise ValueError(f"output array {out.shape} {out.dtype} != {(N, *pp.shape)} {P.PATCH_DTYPE}")
    n_ch = len(pp.names)
    stats = np.full((N, len(STAT_COLUMNS)), np.nan)
    done = np.zeros(N, dtype=bool)
    ch_min = np.full(n_ch, np.inf)
    ch_max = np.full(n_ch, -np.inf)
    f16_err = np.zeros(n_ch)
    stored = samples["slope_mean"].to_numpy(dtype=np.float64)
    groups = list(samples.groupby("sheet", sort=True))
    bar = progress(groups, desc="patches", unit="sheet") if show_progress else groups
    ex = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for sheet, g in bar:
            idx = g.index.to_numpy()
            rows, cols = g["row"].to_numpy(dtype=np.int64), g["col"].to_numpy(dtype=np.int64)
            win = open_window(str(sheet), rows, cols)
            lr, lc = rows - win.row_off, cols - win.col_off

            def one(k: int, win: P.SheetWindow = win, lr: np.ndarray = lr, lc: np.ndarray = lc,
                    idx: np.ndarray = idx):
                try:
                    ch, _, st = extract_patch(win.z, win.susc, int(lr[k]), int(lc[k]), cfg_store, px)
                    f16 = P.to_float16(ch)
                except P.PatchError as e:
                    raise P.PatchError(f"{win.sheet}, sample id {int(idx[k])}: {e}") from e
                err = np.abs(f16.astype(np.float64) - ch).max(axis=(1, 2))
                return f16, st, ch.min(axis=(1, 2)), ch.max(axis=(1, 2)), err

            results = ex.map(one, range(len(idx))) if ex is not None else map(one, range(len(idx)))
            for i, (f16, st, lo, hi, err) in zip(idx, results):
                d = abs(st["slope_mean"] - stored[i])
                if not d < P.SLOPE_MEAN_TOL:
                    raise P.PatchError(f"slope_mean of sample id {int(i)} recomputed from the centre crop differs "
                                       f"from the samples by {d:.3g} deg (tolerance {P.SLOPE_MEAN_TOL:g})")
                out[i] = f16
                stats[i] = [st[k] for k in STAT_COLUMNS]
                done[i] = True
                np.minimum(ch_min, lo, out=ch_min)
                np.maximum(ch_max, hi, out=ch_max)
                np.maximum(f16_err, err, out=f16_err)
            del win
    finally:
        if ex is not None:
            ex.shutdown()
    if not done.all():  # pragma: no cover - every row belongs to one sheet group
        raise AssertionError(f"{int((~done).sum())} rows were not extracted")
    st = pd.DataFrame(stats, columns=list(STAT_COLUMNS))
    info = {
        "n_patches": N, "n_sheets": len(groups), "stored_px": pp.px, "centre_px": px, "channels": list(pp.names),
        "channel_min": {n: float(v) for n, v in zip(pp.names, ch_min)},
        "channel_max": {n: float(v) for n, v in zip(pp.names, ch_max)},
        "float16_max_abs_error": {n: float(v) for n, v in zip(pp.names, f16_err)},
        "max_slope_mean_diff_deg": float(np.abs(st["slope_mean"].to_numpy() - stored).max(initial=0.0)),
    }
    return P.Extraction(stats=st, info=info)


def summarise_d1(meta: pd.DataFrame, cfg_store: Mapping[str, Any], sheet_fold: Mapping[str, int]) -> dict[str, Any]:
    """The replication's dataset summary of D1 (aggregate counts only), plus counts by outer fold."""
    out = P.summarise(meta, cfg_store)
    out["by_outer_fold"] = P._by(meta.assign(outer_fold=meta["sheet"].map(sheet_fold)), "outer_fold")
    return out


# ======================================================================================================================
# Verification
# ======================================================================================================================


def verify_d1(cfg_store: Mapping[str, Any], base: Mapping[str, Any], patches_path: Path, meta_path: Path,
              sheets: pd.DataFrame, sources: Mapping[str, P.SheetSource], splits: Mapping[str, Any], *,
              samples: pd.DataFrame | None = None, build_info: Mapping[str, Any] | None = None,
              n_check: int = 200, full_hash: bool = True, chunk: int = 128) -> list[P.Check]:
    """The replication's dataset checks (P1-10), generalised to D1, plus D1's own. Returns one `Check` per item and
    never raises for a data problem.

    Generalised: the shape is (N, 7, stored, stored); the patch rule is checked on the stored square; the alignment
    re-extracts the stored patch (bit-identical) and the centre crop's statistics. Added: the storage order (sorted by
    outer fold; every row's fold is its sheet's), no row on a reserved sheet, and the crop rule: the centre crop
    equals the 150 px patch extracted at the same corner by the replication's code.
    """
    checks: list[P.Check] = []

    def run(name: str, f: Callable[[], str], level: str = "fail") -> bool:
        try:
            checks.append(P.Check(name, True, f(), level))
            return True
        except Exception as e:  # noqa: BLE001 - every problem becomes a reported failure
            checks.append(P.Check(name, False, f"{type(e).__name__}: {e}", level))
            return False

    pp = P.patch_params(dict(cfg_store))
    sp = S.sampling_params(cfg_store)
    px = int(base["patch"]["px"])
    state: dict[str, Any] = {}

    def files() -> str:
        for p in (patches_path, meta_path):
            if not Path(p).is_file():
                raise FileNotFoundError(p)
        state["meta"] = P.read_meta(meta_path)
        return f"{Path(patches_path).name}, {Path(meta_path).name} ({len(state['meta']):,} rows)"

    if not run("files", files):
        return checks
    meta: pd.DataFrame = state["meta"]
    N = len(meta)

    def header() -> str:
        shape, fortran, dtype, offset = P.npy_header(patches_path)
        state["offset"] = offset
        if dtype != P.PATCH_DTYPE or fortran:
            raise AssertionError(f"dtype {dtype}, fortran_order {fortran}; expected {P.PATCH_DTYPE}, C order")
        if shape != (N, *pp.shape):
            raise AssertionError(f"shape {shape} != {(N, *pp.shape)}")
        size = Path(patches_path).stat().st_size
        want = offset + N * int(np.prod(pp.shape)) * P.PATCH_DTYPE.itemsize
        if size != want:
            raise AssertionError(f"{size:,} bytes, expected {want:,}")
        return f"{shape} {dtype}, {size / 2**30:.2f} GiB"

    header_ok = run("shape_dtype_size", header)

    def values() -> str:
        mm = np.load(patches_path, mmap_mode="r")
        lo = np.full(len(pp.names), np.inf)
        hi = np.full(len(pp.names), -np.inf)
        bad: list[int] = []
        for i in range(0, N, chunk):
            a = np.asarray(mm[i:i + chunk], dtype=np.float32)
            fin = np.isfinite(a).all(axis=(1, 2, 3))
            if not fin.all():
                bad += (np.flatnonzero(~fin) + i).tolist()
                a = np.where(np.isfinite(a), a, np.nan)
            with np.errstate(invalid="ignore"):
                np.fmin(lo, np.nanmin(a, axis=(0, 2, 3)), out=lo)
                np.fmax(hi, np.nanmax(a, axis=(0, 2, 3)), out=hi)
        del mm
        if bad:
            raise AssertionError(f"{len(bad)} patches with NaN or inf, first ids {bad[:5]}")
        amax = float(max(np.abs(lo).max(), np.abs(hi).max()))
        if not amax < P.FLOAT16_MAX:
            raise AssertionError(f"|value| reaches {amax:g}, the float16 maximum")
        out = []
        for n, (a, b) in P.CHANNEL_BOUNDS.items():
            k = pp.names.index(n)
            if not (lo[k] >= a and hi[k] <= b):
                raise AssertionError(f"{n} spans [{lo[k]:g}, {hi[k]:g}], outside [{a:g}, {b:g}]")
            out.append(f"{n} [{lo[k]:.3g}, {hi[k]:.3g}]")
        return f"every value finite, max |value| {amax:.4g}; " + ", ".join(out)

    if header_ok:
        run("values", values)

    def columns_ids_labels() -> str:
        if tuple(meta.columns) != P.META_COLUMNS:
            raise AssertionError(f"columns differ from META_COLUMNS: {list(meta.columns)}")
        bad = [k for k in STAT_COLUMNS if not np.isfinite(meta[k].to_numpy()).all()]
        if bad:
            raise AssertionError(f"non-finite statistics in {bad}")
        if not (meta["id"].to_numpy() == np.arange(N)).all():
            raise AssertionError("id is not the row number")
        src = meta["source"]
        if not src.isin(S.SOURCES).all() or not ((meta["label"] == 1) == (src == "positive")).all():
            raise AssertionError("labels and sources are inconsistent")
        if not ((meta["pair_id"] < 0) == (src == "background")).all():
            raise AssertionError("pair_id -1 is not the same as source 'background'")
        return f"{len(P.META_COLUMNS)} columns, ids = row numbers, labels and sources consistent"

    run("meta", columns_ids_labels)

    def pairs() -> str:
        m = meta[meta["pair_id"] >= 0]
        c = m.groupby(["pair_id", "label"]).size().unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0)
        if ((c[0] != 1) | (c[1] != 1)).any():
            raise AssertionError("a pair_id without exactly one positive and one negative")
        pos = m[m["label"] == 1].set_index("pair_id")
        neg = m[m["label"] == 0].set_index("pair_id").loc[pos.index]
        if not (neg["stratum"].to_numpy() == pos["stratum"].to_numpy()).all():
            raise AssertionError("a negative outside its positive's stratum")
        want = np.array([S.MATCH_LEVELS[int(v)][1] for v in neg["match_level"]], dtype=np.int64)
        if not (np.abs(neg["slope_bin"].to_numpy() - pos["slope_bin"].to_numpy()) == want).all():
            raise AssertionError("the slope-bin rule fails for some match level")
        n_bg = int((meta["pair_id"] < 0).sum())
        if n_bg != len(pos):
            raise AssertionError(f"{n_bg} background patches, {len(pos)} positives")
        return f"{len(pos):,} pairs, same stratum, bin rule per level; {n_bg:,} background patches"

    run("pairs", pairs)

    if samples is not None:
        def vs_samples() -> str:
            if len(samples) != N:
                raise AssertionError(f"{len(samples)} samples vs {N} meta rows")
            for k in P.META_SAMPLE_COLUMNS + ("slope_mean",):
                if not (meta[k].to_numpy() == samples[k].to_numpy()).all():
                    raise AssertionError(f"column {k} differs from the samples")
            return "every sample column equals samples.parquet, row by row"

        run("meta_vs_samples", vs_samples)

    def folds() -> str:
        f = meta["sheet"].map(sheet_folds(splits))
        if f.isna().any():
            raise AssertionError("a row on a sheet without an outer fold (a reserved or non-stage-1 sheet)")
        f = f.astype(np.int64).to_numpy()
        if (np.diff(f) < 0).any():
            raise AssertionError("rows are not sorted by outer fold")
        key = meta["block"].map(inner_val_key(splits)).astype(np.int64).to_numpy()
        same = f[1:] == f[:-1]
        if (np.diff(key)[same] < 0).any():
            raise AssertionError("rows are not grouped by inner-validation key within a fold")
        reserved = set(sheets.loc[sheets["is_stage2"].astype(bool), "sheet"])
        if reserved & set(meta["sheet"]):
            raise AssertionError("a row on a reserved sheet")
        return ("rows sorted by outer fold, then by inner-validation key; "
                + ", ".join(f"fold {k}: {int((f == k).sum()):,}" for k in np.unique(f)))

    run("storage_order", folds)

    def patch_rule() -> str:
        sh = sheets.set_index("sheet")
        if not sh.loc[meta["sheet"].unique(), "is_stage1"].astype(bool).all():
            raise AssertionError("a patch on a sheet that is not a stage-1 sheet")
        h = sp.half_m
        for s, g in meta.groupby("sheet", sort=False):
            grid = S.grid_of_sheet(sh.loc[s], sp.cell_m, sp.grid_origin)
            x, y = grid.xy(g["row"].to_numpy(), g["col"].to_numpy())
            if not ((x == g["x"].to_numpy()).all() and (y == g["y"].to_numpy()).all()):
                raise AssertionError(f"{s}: x, y are not the pixel corners (row, col)")
            r, c = g["row"].to_numpy(), g["col"].to_numpy()
            H, W = grid.n_rows - 1, grid.n_cols - 1
            if ((r - pp.ctx_half < 0) | (r + pp.ctx_half > H) | (c - pp.ctx_half < 0) | (c + pp.ctx_half > W)).any():
                raise AssertionError(f"{s}: a stored patch plus context leaves the raster")
        sq = shapely.box(meta["x"] - h, meta["y"] - h, meta["x"] + h, meta["y"] + h)
        if not shapely.covered_by(sq, sh.loc[meta["sheet"], "geometry"].to_numpy()).all():
            raise AssertionError("a stored patch square leaves its sheet")
        s2 = sh.loc[sh["is_stage2"].astype(bool), "geometry"].to_numpy()
        tree = shapely.STRtree(s2)
        ip, _ = tree.query(sq, predicate="dwithin", distance=sp.stage2_buffer_m)
        if ip.size:
            raise AssertionError(f"{len(np.unique(ip))} stored squares within {sp.stage2_buffer_m:g} m of a reserved "
                                 "sheet")
        _, dd = tree.query_nearest(sq, return_distance=True, all_matches=False)
        return (f"{N:,} stored {2 * h:g} m squares inside their stage-1 sheet; nearest reserved sheet "
                f"{float(np.min(dd)):.1f} m (> {sp.stage2_buffer_m:g})")

    run("patch_rule", patch_rule)

    def alignment() -> str:
        if not header_ok:
            raise AssertionError("the patch file header is not valid")
        rows = P.verify_rows(base, N, n_check)
        mm = np.load(patches_path, mmap_mode="r")
        worst_stat = worst_crop = 0.0
        for s, g in meta.iloc[rows].groupby("sheet", sort=True):
            src = sources[str(s)]
            for i, r, c in zip(g.index, g["row"].to_numpy(), g["col"].to_numpy()):
                win = P.read_sheet_window(src, np.array([r]), np.array([c]), cfg_store)
                lr, lc = int(r - win.row_off), int(c - win.col_off)
                ch, cen, st = extract_patch(win.z, win.susc, lr, lc, cfg_store, px)
                if not np.array_equal(P.to_float16(ch).view(np.uint16), np.asarray(mm[i]).view(np.uint16)):
                    raise AssertionError(f"patches[{i}] differs from the re-extracted patch of meta row {i}")
                got = np.array([st[k] for k in STAT_COLUMNS])
                want = meta.loc[i, list(STAT_COLUMNS)].to_numpy(dtype=np.float64)
                tol = np.where(np.array(STAT_COLUMNS) == "slope_mean", P.SLOPE_MEAN_TOL, P.STAT_RTOL)
                if not (np.abs(got - want) <= tol * np.maximum(1.0, np.abs(want))).all():
                    raise AssertionError(f"meta row {i}: statistics differ from the re-extracted centre crop")
                worst_stat = max(worst_stat, float(np.max(np.abs(got - want))))
                ref = patch_channels(win.z, lr, lc, dict(base))         # the replication's 150 px patch
                worst_crop = max(worst_crop, float(np.max(np.abs(cen - ref))))
        del mm
        if not worst_crop < 1e-9:
            raise AssertionError(f"a centre crop differs from the 150 px patch by {worst_crop:.3g}")
        return (f"{len(rows)} seeded rows: stored patches bit-identical, statistics within {worst_stat:.2g}, "
                f"centre crop = 150 px patch within {worst_crop:.2g}")

    run("alignment_and_crop", alignment)

    if build_info is not None:
        def info() -> str:
            if build_info["meta"]["sha256"] != P.sha256_file(meta_path):
                raise AssertionError("meta.csv sha256 differs from build_info.json")
            if int(build_info["meta"]["rows"]) != N or list(build_info["patches"]["shape"]) != [N, *pp.shape]:
                raise AssertionError("build_info.json rows/shape differ")
            if full_hash and build_info["patches"].get("sha256") != P.sha256_file(patches_path):
                raise AssertionError("patches.npy sha256 differs from build_info.json")
            return "meta.csv" + (" and patches.npy" if full_hash else "") + " sha256 as recorded"

        run("build_info", info)
    return checks


def sheet_folds(splits: Mapping[str, Any]) -> dict[str, int]:
    """Sheet -> outer fold, from `data/improve/splits.json`."""
    return {s: int(k) for k, v in splits["outer_folds"].items() for s in v["sheets"]}


def disk_bytes(n: int, cfg_store: Mapping[str, Any]) -> int:
    return int(n * math.prod(P.patch_params(dict(cfg_store)).shape) * P.PATCH_DTYPE.itemsize)
