"""Tests for `landslide.improve.splits`: the stratified outer folds, inner validation within strata, the dev-sheet
distance and eligibility rules, a synthetic end-to-end build, and one `needs_data` check of the built
`data/improve/splits.json`."""

import copy
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import box

from landslide.improve import splits as IS
from landslide.improve.config import load_improve_config, splits_hash, splits_rng
from landslide.improve.paths import ImprovePaths
from landslide.splits import STRATA

CFG = load_improve_config()


def _blocks(counts: dict[str, list[int]]) -> pd.DataFrame:
    rows = [{"block": f"{s}-{i:03d}", "stratum": s, "n_eligible": n, "n_sheets": 1, "sheets": [f"{s}-{i:03d}-s"]}
            for s, ns in counts.items() for i, n in enumerate(ns, start=1)]
    return pd.DataFrame(rows)


# ---- outer folds ----

def test_outer_folds_balance_every_stratum():
    rng = np.random.default_rng(0)
    counts = {"F_ZLMS": list(rng.integers(5, 800, 34)), "F_other": list(rng.integers(1, 80, 18)),
              "N_ZLMS": list(rng.integers(1, 60, 18)), "N_other": list(rng.integers(1, 300, 96))}
    bt = _blocks(counts)
    folds = IS.assign_outer_folds(bt, CFG)
    assert set(folds) == set(bt["block"]) and set(folds.values()) == set(range(5))
    bt["fold"] = bt["block"].map(folds)
    for s in STRATA:
        per = bt[bt["stratum"] == s].groupby("fold")["n_eligible"].sum().reindex(range(5), fill_value=0)
        # Greedy to the least-loaded fold: the spread is at most the largest block of the stratum.
        assert per.max() - per.min() <= bt.loc[bt["stratum"] == s, "n_eligible"].max()
    assert IS.assign_outer_folds(bt, CFG) == folds                       # deterministic
    other = copy.deepcopy(CFG)
    other["splits"]["seed"] += 1
    assert IS.assign_outer_folds(bt, other) != folds                     # the seed matters


def test_outer_folds_need_every_stratum_in_the_order():
    bad = copy.deepcopy(CFG)
    bad["splits"]["outer_folds"]["strata_order"] = ["F_ZLMS", "N_other", "F_other"]
    with pytest.raises(ValueError):
        IS.assign_outer_folds(_blocks({"F_ZLMS": [1]}), bad)


# ---- inner validation ----

def test_add_until_reaches_frac_minimally():
    bn = {f"b{i}": n for i, n in enumerate([5, 40, 7, 13, 22, 9, 31, 2])}
    chosen = IS.add_until(bn, 0.15, splits_rng(CFG, "inner_val", 0, 0))
    total = sum(bn.values())
    assert sum(bn[b] for b in chosen) * 100 >= 15 * total
    assert sum(bn[b] for b in chosen[:-1]) * 100 < 15 * total            # the last block was needed
    assert IS.add_until({"a": 15, "b": 85}, 0.15, np.random.default_rng(1)) in (["a"], ["b"])


def test_inner_val_is_drawn_within_each_stratum():
    bt = _blocks({"F_ZLMS": [30, 20, 25, 10, 40, 15], "N_other": [3, 8, 5, 9, 4, 6, 7]})
    iv = IS.inner_val_blocks("outer_0", bt, CFG)
    for s in ("F_ZLMS", "N_other"):
        b = bt[bt["stratum"] == s]
        got = b.loc[b["block"].isin(iv), "n_eligible"].sum()
        assert got * 100 >= 15 * b["n_eligible"].sum() and got < b["n_eligible"].sum()
    assert iv == sorted(iv) and IS.inner_val_blocks("outer_0", bt, CFG) == iv
    with pytest.raises(ValueError, match="every N_ZLMS"):
        IS.inner_val_blocks("final", _blocks({"F_ZLMS": [30, 20], "N_ZLMS": [5]}), CFG)


def test_training_blocks():
    bt = _blocks({"F_ZLMS": [1, 2, 3]})
    folds = dict(zip(bt["block"], [0, 1, 0]))
    assert IS.training_blocks("outer_0", bt, folds) == ["F_ZLMS-002"]
    assert IS.training_blocks("final", bt, folds) == sorted(bt["block"])
    with pytest.raises(ValueError):
        IS.training_blocks("a_f0", bt, folds)


# ---- dev sheets ----

def _sheet(name, x0, fold, *, full=True, n=6, valid=True, stage2=False, flysch=False):
    return {"sheet": name, "geometry": box(x0, 0, x0 + 1000, 1000), "fold": fold, "full": full, "n_eligible": n,
            "dtm_all_valid": valid, "is_stage1": not stage2, "is_stage2": stage2, "flysch": flysch}


DEV_SHEETS = gpd.GeoDataFrame([
    _sheet("A", 0, 0),                 # 1,000 m from C (fold 1): candidate
    _sheet("B", 1000, 0),              # touches C: no
    _sheet("C", 2000, 1),
    _sheet("D", 3300, 0),              # exactly 300 m from C: no ("more than")
    _sheet("E", 10000, 0),             # isolated: candidate
    _sheet("F", 20000, 0),             # 100 m from a reserved sheet: no
    _sheet("R", 21100, None, stage2=True),
    _sheet("G", 30000, 0, n=4),        # too few eligible polygons
    _sheet("H", 32000, 0, full=False),
    _sheet("I", 34000, 0, valid=False),
    _sheet("J", 40000, 1),             # isolated, fold 1: candidate
    _sheet("K", 42000, 1),
], crs="EPSG:5514")


def _dev_cfg(n_folds=2, per_fold=2):
    c = copy.deepcopy(CFG)
    c["splits"]["outer_folds"]["n"] = n_folds
    c["splits"]["dev_sheets"]["per_fold"] = per_fold
    return c


def test_dev_candidates_apply_distance_and_eligibility():
    s1 = DEV_SHEETS[DEV_SHEETS["is_stage1"]]
    cand = IS.dev_candidates(DEV_SHEETS, dict(zip(s1["sheet"], s1["fold"].astype(int))), _dev_cfg())
    assert cand == {0: ["A", "E"], 1: ["J", "K"]}


def test_draw_dev_sheets_is_seeded_and_needs_enough_candidates():
    cand = {0: ["s1", "s2", "s3", "s4", "s5"], 1: ["t1", "t2", "t3"]}
    got = IS.draw_dev_sheets(cand, _dev_cfg(per_fold=3))
    assert all(len(v) == 3 and set(v) <= set(cand[k]) and v == sorted(v) for k, v in got.items())
    assert IS.draw_dev_sheets(cand, _dev_cfg(per_fold=3)) == got
    with pytest.raises(ValueError, match="candidates"):
        IS.draw_dev_sheets({0: ["s1", "s2"]}, _dev_cfg(per_fold=3))


# ---- synthetic end to end ----

def _synthetic_sheets() -> tuple[gpd.GeoDataFrame, dict[str, list[str]]]:
    rng = np.random.default_rng(5)
    rows, x = [], 0.0
    for s in STRATA:
        for b in range(1, 7):
            for j in range(2):
                rows.append({"sheet": f"{s}-{b}-{j}", "block": f"{s}-{b:03d}", "stratum": s,
                             "n_eligible": int(rng.integers(5, 30)), "full": True, "dtm_all_valid": True,
                             "flysch": s.startswith("F_"), "kraj": "X", "is_stage1": True, "is_stage2": False,
                             "geometry": box(x, 0, x + 1000, 1000)})
                x += 2000.0                                              # 1 km gaps: no sheet is near another
    for name in ("R1", "R2"):
        rows.append({"sheet": name, "block": None, "stratum": None, "n_eligible": 9, "full": True,
                     "dtm_all_valid": True, "flysch": name == "R1", "kraj": "X", "is_stage1": False,
                     "is_stage2": True, "geometry": box(x, 0, x + 1000, 1000)})
        x += 2000.0
    return gpd.GeoDataFrame(rows, crs="EPSG:5514"), {"flysch": ["R1"], "nonflysch": ["R2"]}


def test_build_end_to_end():
    sheets, reserved = _synthetic_sheets()
    splits, summary = IS.build(sheets, CFG, reserved)
    s1 = set(sheets.loc[sheets["is_stage1"], "sheet"])
    fold_sheets = [set(v["sheets"]) for v in splits["outer_folds"].values()]
    assert set().union(*fold_sheets) == s1 and sum(map(len, fold_sheets)) == len(s1)
    assert all(len(v) == 3 for v in splits["dev_sheets"].values())
    assert summary["dev_sheets"]["n_sheets"] == 15 and summary["stage1"]["n_blocks"] == 24
    assert set(splits["inner_val"]) == set(CFG["splits"]["inner_val"]["runs"])
    for k in range(5):
        assert not set(splits["inner_val"][f"outer_{k}"]) & set(splits["outer_folds"][str(k)]["blocks"])
    assert IS.build(sheets, CFG, reserved) == (splits, summary)
    with pytest.raises(ValueError, match="reserved"):
        IS.build(sheets, CFG, {"flysch": ["R1"], "nonflysch": ["X"]})


# ---- the built file ----

@pytest.mark.needs_data
@pytest.mark.skipif(not ImprovePaths().splits_json.exists() or not ImprovePaths().base.sheets_parquet.exists(),
                    reason="data/improve/splits.json is not built")
def test_built_improve_splits_are_consistent():
    ip = ImprovePaths()
    sp = json.loads(ip.splits_json.read_text(encoding="utf-8"))
    assert sp["splits_hash"] == splits_hash(CFG), "splits.json is stale: rebuild it"
    sheets = gpd.read_parquet(ip.base.sheets_parquet)
    s1 = sheets[sheets["is_stage1"]]
    reserved = set(sp["reserved"]["flysch"]) | set(sp["reserved"]["nonflysch"])
    assert reserved == set(sheets.loc[sheets["is_stage2"], "sheet"]) and len(reserved) == 20

    fold_of = {}
    for k, v in sp["outer_folds"].items():
        for s in v["sheets"]:
            assert s not in fold_of
            fold_of[s] = int(k)
    assert set(fold_of) == set(s1["sheet"]) and not reserved & set(fold_of)
    assert sorted(b for v in sp["outer_folds"].values() for b in v["blocks"]) == sorted(s1["block"].unique())

    for k, v in sp["outer_folds"].items():
        iv = set(sp["inner_val"][f"outer_{k}"])
        assert iv and not iv & set(v["blocks"])
    assert set(sp["inner_val"]["final"]) < set(s1["block"])

    by = sheets.set_index("sheet")
    ds = CFG["splits"]["dev_sheets"]
    for k, dev in sp["dev_sheets"].items():
        assert len(dev) == ds["per_fold"]
        others = shapely.union_all(np.concatenate([
            s1.loc[s1["sheet"].map(fold_of) != int(k)].geometry.values,
            sheets.loc[sheets["is_stage2"]].geometry.values]))
        for s in dev:
            r = by.loc[s]
            assert fold_of[s] == int(k) and bool(r["full"]) and bool(r["dtm_all_valid"])
            assert int(r["n_eligible"]) >= ds["min_eligible_polygons"]
            assert shapely.distance(r.geometry, others) > ds["min_dist_m"]
