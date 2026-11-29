"""Outer folds, inner validation and dev sheets of the improvement protocol (task I-01; PLAN_IMPROVEMENT.md §4).

- **Outer folds.** The replication's 166 stage-1 blocks (15 km cells nested in the four strata) go to 5 folds,
  stratum by stratum, each block to the fold with the fewest eligible polygons of its stratum. Every fold then holds
  a similar share of every stratum, so the two folds that Night 1 screens on are representative of the whole.
- **Inner validation.** The replication's rule (D10) applied within each stratum of a run's training blocks.
- **Dev sheets.** Per outer fold, a seeded draw of full sheets far enough from every other fold's stage-1 sheets and
  from the reserved sheets that no detection window (with its channel context) overlaps them.

Every shuffle starts from the items sorted by id and uses a stream of `splits.seed` (`landslide.improve.config.
splits_rng`), keyed by the stratum's index in `STRATA` (never by the processing order), so a result depends only on
the ids, their counts and the config.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from fractions import Fraction
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from landslide.improve.config import splits_rng
from landslide.splits import STRATA


def _permuted(items: Iterable[str], rng: np.random.Generator) -> list[str]:
    """The items sorted, then permuted with `rng.permutation`."""
    s = sorted(items)
    return [s[k] for k in rng.permutation(len(s))]


def block_table(sheets: pd.DataFrame) -> pd.DataFrame:
    """One row per stage-1 block: block, stratum, n_sheets, n_eligible, sheets (sorted)."""
    s1 = sheets[sheets["is_stage1"]]
    if s1["block"].isna().any():
        raise ValueError("a stage-1 sheet has no block")
    bt = (s1.groupby("block", sort=True)
          .agg(stratum=("stratum", "first"), n_stratum=("stratum", "nunique"), n_sheets=("sheet", "size"),
               n_eligible=("n_eligible", "sum"), sheets=("sheet", lambda v: sorted(v)))
          .reset_index())
    if (bt["n_stratum"] != 1).any():
        raise ValueError("a block spans two strata")
    if not set(bt["stratum"]) <= set(STRATA):
        raise ValueError(f"unknown strata {sorted(set(bt['stratum']) - set(STRATA))}")
    bt["n_eligible"] = bt["n_eligible"].astype(int)
    return bt.drop(columns="n_stratum")


# ======================================================================================================================
# Outer folds
# ======================================================================================================================


def assign_outer_folds(blocks: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, int]:
    """Block -> outer fold (`splits.outer_folds.rule`)."""
    of = cfg["splits"]["outer_folds"]
    n = int(of["n"])
    order = list(of["strata_order"])
    if sorted(order) != sorted(STRATA):
        raise ValueError(f"splits.outer_folds.strata_order must list each of {STRATA} once")
    total = [0] * n
    out: dict[str, int] = {}
    for s in order:
        bs = blocks[blocks["stratum"] == s]
        bn = dict(zip(bs["block"], bs["n_eligible"].astype(int)))
        perm = sorted(_permuted(bn, splits_rng(cfg, "outer_folds", STRATA.index(s))), key=lambda b: -bn[b])
        in_stratum = [0] * n
        for b in perm:
            f = min(range(n), key=lambda k: (in_stratum[k], total[k], k))
            out[b] = f
            in_stratum[f] += bn[b]
            total[f] += bn[b]
    return out


# ======================================================================================================================
# Inner validation
# ======================================================================================================================


def add_until(block_n: Mapping[str, int], frac: float, rng: np.random.Generator) -> list[str]:
    """D10 with a generator: blocks in seeded random order are added until they hold >= `frac` of the polygons.
    Exact comparison (`frac` as a decimal fraction). Returns the blocks in the order they were added."""
    total = sum(int(v) for v in block_n.values())
    f = Fraction(str(frac))
    chosen: list[str] = []
    acc = 0
    for b in _permuted(block_n, rng):
        if acc * f.denominator >= f.numerator * total:
            break
        chosen.append(b)
        acc += int(block_n[b])
    return chosen


def training_blocks(run: str, blocks: pd.DataFrame, folds: Mapping[str, int]) -> list[str]:
    """The blocks a run trains on (train + inner-val): every fold but k for `outer_<k>`, every block for `final`."""
    if run == "final":
        return sorted(blocks["block"])
    if run.startswith("outer_"):
        k = int(run.removeprefix("outer_"))
        return sorted(b for b in blocks["block"] if folds[b] != k)
    raise ValueError(f"unknown run {run!r}")


def inner_val_blocks(run: str, train: pd.DataFrame, cfg: dict[str, Any]) -> list[str]:
    """The run's inner-val blocks (`splits.inner_val.rule`), sorted. `train` holds the run's training blocks."""
    iv = cfg["splits"]["inner_val"]
    idx = int(iv["runs"][run])
    chosen: list[str] = []
    for i, s in enumerate(STRATA):
        bs = train[train["stratum"] == s]
        if bs.empty:
            continue
        bn = dict(zip(bs["block"], bs["n_eligible"].astype(int)))
        c = add_until(bn, float(iv["frac"]), splits_rng(cfg, "inner_val", idx, i))
        if len(c) == len(bn):
            raise ValueError(f"run {run}: inner validation would take every {s} training block")
        chosen += c
    return sorted(chosen)


# ======================================================================================================================
# Dev sheets
# ======================================================================================================================


def dev_candidates(sheets: gpd.GeoDataFrame, sheet_fold: Mapping[str, int],
                   cfg: dict[str, Any]) -> dict[int, list[str]]:
    """Per outer fold, the sheets eligible as dev sheets (`splits.dev_sheets.rule`), sorted.

    `sheets` needs columns sheet, is_stage1, is_stage2, full, n_eligible, dtm_all_valid and the sheet geometry in a
    metric CRS. Distances are exact GEOS distances between the sheet polygons; "more than" is strict.
    """
    ds = cfg["splits"]["dev_sheets"]
    n = int(cfg["splits"]["outer_folds"]["n"])
    s1 = sheets[sheets["is_stage1"]].copy()
    s1["fold"] = s1["sheet"].map(sheet_fold)
    if s1["fold"].isna().any():
        raise ValueError("a stage-1 sheet has no outer fold")
    reserved = sheets[sheets["is_stage2"]].geometry.values
    out: dict[int, list[str]] = {}
    for k in range(n):
        own = s1[s1["fold"] == k]
        ok = own["n_eligible"].to_numpy() >= int(ds["min_eligible_polygons"])
        if ds["full_sheets_only"]:
            ok &= own["full"].to_numpy(dtype=bool)
        if ds["require_valid_dtm"]:
            ok &= own["dtm_all_valid"].to_numpy(dtype=bool)
        others = shapely.union_all(np.concatenate([s1.loc[s1["fold"] != k].geometry.values, reserved]))
        dist = shapely.distance(own.geometry.values, others)
        ok &= dist > float(ds["min_dist_m"])
        out[k] = sorted(own.loc[ok, "sheet"])
    return out


def draw_dev_sheets(candidates: Mapping[int, list[str]], cfg: dict[str, Any]) -> dict[int, list[str]]:
    """Per fold, the first `per_fold` candidates in seeded random order (stream dev_sheets, key fold), sorted."""
    per = int(cfg["splits"]["dev_sheets"]["per_fold"])
    out: dict[int, list[str]] = {}
    for k, cand in sorted(candidates.items()):
        c = sorted(cand)
        if len(c) < per:
            raise ValueError(f"outer fold {k}: {len(c)} dev-sheet candidates, {per} needed")
        perm = splits_rng(cfg, "dev_sheets", k).permutation(len(c))
        out[k] = sorted(c[i] for i in perm[:per])
    return out


# ======================================================================================================================
# The whole build
# ======================================================================================================================


def _strata_counts(bt: pd.DataFrame) -> dict[str, dict[str, int]]:
    return {s: {"n_blocks": int((bt["stratum"] == s).sum()),
                "n_sheets": int(bt.loc[bt["stratum"] == s, "n_sheets"].sum()),
                "n_eligible": int(bt.loc[bt["stratum"] == s, "n_eligible"].sum())} for s in STRATA}


def _d0_counts(meta: pd.DataFrame, sheets: Iterable[str]) -> dict[str, int]:
    m = meta[meta["sheet"].isin(set(sheets))]
    src = m["source"]
    return {"positives": int((src == "positive").sum()), "background": int((src == "background").sum()),
            "matched_negatives": int(((src != "positive") & (src != "background")).sum())}


def build(sheets: gpd.GeoDataFrame, cfg: dict[str, Any], reserved: Mapping[str, Iterable[str]],
          d0_meta: pd.DataFrame | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """The split lists (for `data/improve/splits.json`) and their aggregate summary (tracked).

    `reserved` is the replication's 20 sheets ({flysch, nonflysch}); they must be exactly the sheets flagged
    `is_stage2`. `d0_meta` (the replication's `meta.csv`) adds D0 row counts per fold to the summary.
    """
    res = {"flysch": sorted(reserved["flysch"]), "nonflysch": sorted(reserved["nonflysch"])}
    if set(sheets.loc[sheets["is_stage2"], "sheet"]) != set(res["flysch"]) | set(res["nonflysch"]):
        raise ValueError("the sheets flagged is_stage2 are not the replication's 20 reserved sheets")
    if (sheets["is_stage1"] & sheets["is_stage2"]).any():
        raise ValueError("a reserved sheet is flagged stage-1")

    bt = block_table(sheets)
    folds = assign_outer_folds(bt, cfg)
    n = int(cfg["splits"]["outer_folds"]["n"])
    bt["fold"] = bt["block"].map(folds)
    sheet_fold = {s: int(f) for f, ss in zip(bt["fold"], bt["sheets"]) for s in ss}

    runs = list(cfg["splits"]["inner_val"]["runs"])
    inner = {}
    for run in runs:
        tb = training_blocks(run, bt, folds)
        inner[run] = inner_val_blocks(run, bt[bt["block"].isin(tb)], cfg)

    cand = dev_candidates(sheets, sheet_fold, cfg)
    dev = draw_dev_sheets(cand, cfg)

    # ---- consistency checks (raise; the summary records that they ran) ----
    s1 = sheets[sheets["is_stage1"]]
    if set(sheet_fold) != set(s1["sheet"]):
        raise AssertionError("not every stage-1 sheet has exactly one outer fold")
    reserved_all = set(res["flysch"]) | set(res["nonflysch"])
    if reserved_all & set(sheet_fold):
        raise AssertionError("a reserved sheet is in an outer fold")
    for run, iv in inner.items():
        tb = set(training_blocks(run, bt, folds))
        if not set(iv) < tb:
            raise AssertionError(f"{run}: inner-val blocks are not a proper subset of its training blocks")
    for k, ss in dev.items():
        if any(sheet_fold[s] != k for s in ss):
            raise AssertionError(f"a dev sheet of fold {k} is not in fold {k}")

    by_sheet = sheets.set_index("sheet")
    splits = {
        "reserved": res,
        "stage1_sheets": sorted(s1["sheet"]),
        "outer_folds": {str(k): {"blocks": sorted(b for b, f in folds.items() if f == k),
                                 "sheets": sorted(s for s, f in sheet_fold.items() if f == k),
                                 "n_eligible": int(bt.loc[bt["fold"] == k, "n_eligible"].sum())} for k in range(n)},
        "inner_val": inner,
        "dev_sheets": {str(k): v for k, v in dev.items()},
        "blocks": {r.block: {"stratum": r.stratum, "outer_fold": int(r.fold), "n_eligible": int(r.n_eligible),
                             "sheets": list(r.sheets)} for r in bt.itertuples()},
    }

    # ---- summary: counts, sheet numbers and opaque block ids only ----
    per_fold = {}
    for k in range(n):
        fb = bt[bt["fold"] == k]
        rec: dict[str, Any] = {"n_blocks": int(len(fb)), "n_sheets": int(fb["n_sheets"].sum()),
                               "n_eligible": int(fb["n_eligible"].sum()), "strata": _strata_counts(fb)}
        if d0_meta is not None:
            rec["d0_rows"] = _d0_counts(d0_meta, splits["outer_folds"][str(k)]["sheets"])
        per_fold[str(k)] = rec
    inner_summ = {}
    for run, iv in inner.items():
        tb = bt[bt["block"].isin(training_blocks(run, bt, folds))]
        ivb = tb[tb["block"].isin(iv)]
        strata = {}
        for s in STRATA:
            t_s = int(tb.loc[tb["stratum"] == s, "n_eligible"].sum())
            v_s = int(ivb.loc[ivb["stratum"] == s, "n_eligible"].sum())
            strata[s] = {"n_training_blocks": int((tb["stratum"] == s).sum()),
                         "n_inner_val_blocks": int((ivb["stratum"] == s).sum()),
                         "n_training_eligible": t_s, "n_inner_val_eligible": v_s,
                         "frac_eligible": round(v_s / t_s, 6) if t_s else None}
        n_t, n_v = int(tb["n_eligible"].sum()), int(ivb["n_eligible"].sum())
        inner_summ[run] = {"n_training_blocks": int(len(tb)), "n_inner_val_blocks": int(len(ivb)),
                           "n_inner_val_sheets": int(ivb["n_sheets"].sum()), "n_training_eligible": n_t,
                           "n_inner_val_eligible": n_v, "frac_eligible": round(n_v / n_t, 6), "strata": strata}
    dev_summ = {}
    for k in range(n):
        dev_summ[str(k)] = {
            "n_candidates": len(cand[k]),
            "n_candidates_flysch": int(sum(bool(by_sheet.at[s, "flysch"]) for s in cand[k])),
            "sheets": [{"sheet": s, "flysch": bool(by_sheet.at[s, "flysch"]), "stratum": by_sheet.at[s, "stratum"],
                        "kraj": by_sheet.at[s, "kraj"], "n_eligible": int(by_sheet.at[s, "n_eligible"]),
                        "block": by_sheet.at[s, "block"]} for s in dev[k]]}
    all_dev = [s for k in range(n) for s in dev[k]]
    summary = {
        "stage1": {"n_sheets": int(len(s1)), "n_blocks": int(len(bt)), "n_eligible": int(bt["n_eligible"].sum()),
                   "strata": _strata_counts(bt)},
        "outer_folds": {"n": n, "strata_order": list(cfg["splits"]["outer_folds"]["strata_order"]),
                        "n_eligible_range": [int(min(v["n_eligible"] for v in per_fold.values())),
                                             int(max(v["n_eligible"] for v in per_fold.values()))],
                        "per_fold": per_fold},
        "inner_val": {"frac": cfg["splits"]["inner_val"]["frac"], "runs": inner_summ},
        "dev_sheets": {"per_fold": dev_summ, "n_sheets": len(all_dev),
                       "n_flysch": int(sum(bool(by_sheet.at[s, "flysch"]) for s in all_dev)),
                       "n_targets": int(sum(int(by_sheet.at[s, "n_eligible"]) for s in all_dev))},
        "checks": {"every_stage1_sheet_in_one_fold": True, "no_reserved_sheet_in_a_fold": True,
                   "inner_val_inside_training_blocks": True, "dev_sheets_in_their_fold": True,
                   "dev_sheets_more_than_min_dist_from_other_folds_and_reserved": True},
    }
    return splits, summary
