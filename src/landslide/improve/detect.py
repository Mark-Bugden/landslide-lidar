"""Whole-sheet detection on arbitrary sheets (task I-04; `configs/improve.json` `evaluation.outer.dev_sheet_p_at_r50`).

The replication's stage-2 code does the work, unchanged:
- `landslide.stage2`: the lattice of window centres, the CNN window scores (8-view TTA per seed model, then the mean
  over the seeds), NMS with each sheet's tie-breaking jitter, the pooled object matching and the PR sweep;
- `landslide.evaluate`: the post hoc sheet bootstrap of P@R50, where a replicate that never reaches 50 % recall
  counts as precision 0, on draws shared by every scorer so they can be compared pairwise.

Two steps, kept apart by GI-3:
1. `score_sheets` (Night 2): each sheet's lattice scored by one or more scorers (a seed ensemble each, e.g. the
   models of one configuration trained on the sheet's own outer run). Written to `<out>/<scorer>/<sheet>.npz` with
   the per-seed probabilities; resumable; computes no metric. The terrain channels of a sheet are computed once
   for all its scorers.
2. `evaluate` (I-08, after the selection-freeze commit): per scorer, NMS per sheet, matching pooled over the sheets,
   P@R50 with its sheet CI; `difference` compares two scorers on the same draws.

`dev_inputs` builds the stage-2 `Inputs` of stage-1 sheets and refuses the 20 reserved sheets. `score_sheets` and
`evaluate` also refuse a reserved sheet unless `allow_reserved` is set, which only Night 3's one-time final check
may do, after its pre-registration commit (rule 2, GI-3). Nothing here reads the susceptibility rasters.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from landslide import metrics as M
from landslide import stage2 as S2
from landslide.channels import channel_params, full_channels
from landslide.evaluate import S2Frame, _draws, _s2_scorer, _scorer_arrays, stage2_not_reached_rule
from landslide.geo import repair
from landslide.logs import get_logger, progress
from landslide.paths import Paths
from landslide.splits import stage2_sheets

log = get_logger("improve.detect")

STRATUM = {True: "flysch", False: "nonflysch"}


# ======================================================================================================================
# Inputs and the reserved sheets
# ======================================================================================================================


def reserved_sheets(base: Mapping[str, Any]) -> set[str]:
    return {s for v in stage2_sheets(base).values() for s in v}


def check_sheets(base: Mapping[str, Any], sheets: Sequence[str], allow_reserved: bool = False) -> None:
    """Raise if a sheet is one of the 20 reserved sheets and `allow_reserved` is not set."""
    hit = sorted(reserved_sheets(base) & set(sheets))
    if hit and not allow_reserved:
        raise ValueError(f"reserved sheets {hit[:5]}: they stay untouched until the final check (Night 3)")


def dev_inputs(base: Mapping[str, Any], paths: Paths, sheets: Sequence[str]) -> S2.Inputs:
    """Stage-2 `Inputs` for stage-1 sheets (the dev sheets), sorted by sheet number, with every register polygon.
    A reserved, unknown or non-stage-1 sheet raises."""
    import geopandas as gpd

    want = sorted(set(sheets))
    check_sheets(base, want)
    sh = gpd.read_parquet(paths.sheets_parquet)
    sel = sh.loc[sh["sheet"].isin(want)].sort_values("sheet").reset_index(drop=True)
    missing = sorted(set(want) - set(sel["sheet"]))
    if missing:
        raise ValueError(f"unknown sheets {missing[:5]}")
    if sel["is_stage2"].astype(bool).any() or not sel["is_stage1"].astype(bool).all():
        raise ValueError("dev sheets must be stage-1 sheets")
    poly = gpd.read_parquet(paths.polygons_parquet)
    return S2.Inputs(sheets=pd.DataFrame(sel), polygons=pd.DataFrame(poly), dtm_path=paths.dtm,
                     susc_path=paths.susceptibility)


# ======================================================================================================================
# Scoring (Night 2)
# ======================================================================================================================


def scores_file(out_dir: Path, scorer: str, sheet: str) -> Path:
    return Path(out_dir) / scorer / f"{sheet}.npz"


def _up_to_date(path: Path, seeds: np.ndarray, tag: str) -> bool:
    if not path.exists():
        return False
    d = S2.load_npz(path)
    return bool(np.array_equal(d["seeds"], seeds) and str(d["tag"]) == tag)


def score_sheets(base: Mapping[str, Any], inputs: S2.Inputs, models: Mapping[str, Sequence[S2.SeedModel]],
                 out_dir: Path, *, tag: str = "", allow_reserved: bool = False, overwrite: bool = False,
                 chunk_windows: int = S2.CNN_CHUNK_WINDOWS, show_progress: bool = False) -> dict[str, Any]:
    """Score every sheet of `inputs` with every scorer of `models` ({scorer: seed models}); write
    `<out_dir>/<scorer>/<sheet>.npz` (row, col, x, y, seeds, probs (n_seeds, n), score = their mean, n_inside,
    n_invalid, tag). A file whose seeds and `tag` (e.g. the improve config hash) match is kept unless `overwrite`.
    Returns per-sheet timings."""
    from landslide.train import deterministic_mode, ensure_cublas_workspace

    check_sheets(base, inputs.sheet_ids, allow_reserved)
    if not models or any(len(m) == 0 for m in models.values()):
        raise ValueError("every scorer needs at least one seed model")
    ensure_cublas_workspace()  # before the models start CUDA
    p = S2.stage2_params(base)
    seeds = {k: np.asarray([m.seed for m in v], dtype=np.int64) for k, v in models.items()}
    k_slope = channel_params(dict(base)).terrain_names.index("slope")
    info: dict[str, Any] = {"sheets": {}}
    t_all = time.perf_counter()
    with deterministic_mode():
        for sheet in progress(inputs.sheet_ids, desc="dev sheets", disable=not show_progress):
            todo = [k for k in models if overwrite or not _up_to_date(scores_file(out_dir, k, sheet), seeds[k], tag)]
            if not todo:
                info["sheets"][sheet] = {"status": "skipped"}
                continue
            t0 = time.perf_counter()
            sr = S2.read_sheet(inputs, sheet, base, with_susc=False)
            terrain = full_channels(sr.z, dict(base))
            lat = S2.build_lattice(sheet, sr.geom, sr.grid, np.isfinite(sr.z), terrain[k_slope], None, p)
            t_channels = time.perf_counter() - t0
            rec: dict[str, Any] = {"status": "done", "n_windows": lat.n, "n_invalid_dropped": lat.n_invalid,
                                   "channels_s": round(t_channels, 2), "scorers": {}}
            for k in todo:
                t1 = time.perf_counter()
                probs = S2.cnn_window_probs(models[k], terrain, sr.z, lat.row, lat.col, base,
                                            chunk_windows=chunk_windows, batch_size=p.batch_size,
                                            show_progress=show_progress, desc=f"{k} {sheet}")
                S2.save_npz(scores_file(out_dir, k, sheet), row=lat.row, col=lat.col, x=lat.x, y=lat.y,
                            seeds=seeds[k], probs=probs, score=S2.cnn_scores(probs),
                            n_inside=np.int64(lat.n_inside), n_invalid=np.int64(lat.n_invalid), tag=np.str_(tag))
                sec = time.perf_counter() - t1
                rec["scorers"][k] = {"seconds": round(sec, 2),
                                     "windows_per_s_per_seed": round(lat.n * len(models[k]) / sec, 1) if sec else None}
            del terrain, sr
            rec["seconds"] = round(time.perf_counter() - t0, 2)
            info["sheets"][sheet] = rec
            log.info("%s: %d windows scored by %s in %.1f s", sheet, lat.n, ", ".join(todo), rec["seconds"])
    info["seconds"] = round(time.perf_counter() - t_all, 2)
    return info


def load_lattices(out_dir: Path, scorer: str, sheets: Sequence[str]) -> dict[str, pd.DataFrame]:
    """A scorer's saved lattices (row, col, x, y, score) for the given sheets."""
    out = {}
    for s in sheets:
        d = S2.load_npz(scores_file(out_dir, scorer, s))
        out[s] = pd.DataFrame({k: d[k] for k in ("row", "col", "x", "y", "score")})
    return out


# ======================================================================================================================
# Evaluation (I-08, after the selection freeze)
# ======================================================================================================================


@dataclass
class DevResult:
    """One scorer's pooled detection result: the replication's stage-2 record (`record`: estimate, reached,
    interpolated precision, max recall, counts, sheet CI, by stratum, ring as FP), its bootstrap and detections."""

    scorer: str
    record: dict[str, Any]
    boot: M.BootstrapResult
    detections: pd.DataFrame


def evaluate(base: Mapping[str, Any], inputs: S2.Inputs, lattices: Mapping[str, Mapping[str, pd.DataFrame]], *,
             allow_reserved: bool = False, register: np.ndarray | None = None) -> dict[str, DevResult]:
    """P@R50 of each scorer over the sheets of `inputs` (`lattices[scorer][sheet]`: row, col, x, y, score).

    Per scorer: NMS per sheet and matching pooled over the sheets (`stage2.evaluate_scorer`); the estimate, its
    breakdowns and the sheet bootstrap as the replication's stage-2 CI (`evaluate._s2_scorer`; `eval.bootstrap`
    draws over the sorted sheets, shared by every scorer). Outer estimates: call only after the selection freeze.
    """
    sheets = inputs.sheet_ids
    check_sheets(base, sheets, allow_reserved)
    if register is None:
        register = repair(inputs.polygons["geometry"].to_numpy())
    spec = M.bootstrap_spec(base)
    level = float(base["eval"]["thresholds"]["stage2_recall"])
    not_reached = stage2_not_reached_rule(base)
    targets = S2.targets_of(inputs)
    strata = {s: STRATUM[f] for s, f in inputs.flysch_of().items()}
    frame = S2Frame.build(sheets, strata, targets[["objectid", "sheet"]])
    if int(frame.n_targets.sum()) == 0:
        raise ValueError("no targets on the evaluated sheets")
    draws = _draws(frame.sheets, spec)
    out = {}
    for scorer, lats in lattices.items():
        res = S2.evaluate_scorer(base, scorer, lats, inputs, register)
        rec, boot = _s2_scorer(*_scorer_arrays(res.detections, frame), frame, level, draws, spec, not_reached)
        rec["n_windows"] = res.n_windows
        out[scorer] = DevResult(scorer, rec, boot, res.detections)
    return out


def difference(results: Mapping[str, DevResult], a: str, b: str) -> dict[str, Any]:
    """P@R50 of `a` minus that of `b`, replicate by replicate on the shared draws (percentile CI)."""
    d = M.paired_differences({a: results[a].boot, b: results[b].boot}, a)[b]
    return {"a": a, "b": b, **d.to_dict()}
