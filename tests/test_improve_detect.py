"""Tests for `landslide.improve.detect` on toy rasters and hand-made lattices (no real data, no trained model):
the reserved sheets are refused, scoring equals the stage-2 CNN scorer with the terrain computed once per sheet and
is resumable, the pooled P@R50 and its sheet bootstrap agree with an independent brute-force computation, and two
scorers are compared on the same draws."""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before anything starts CUDA

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from landslide import stage2 as S2
from landslide.channels import full_channels
from landslide.config import load_config
from landslide.improve import detect as D
from landslide.paths import Paths
from test_stage2 import _inputs_two_sheets, _seed_models, _toy_sheet, lattice_frame, toy_cfg, write_tif

CFG = load_config()
RESERVED = sorted(D.reserved_sheets(CFG))


# ======================================================================================================================
# Inputs and the reserved sheets
# ======================================================================================================================


def test_reserved_sheets_are_the_twenty():
    assert len(RESERVED) == 20
    D.check_sheets(CFG, ["90-00-01"])
    with pytest.raises(ValueError, match="reserved"):
        D.check_sheets(CFG, ["90-00-01", RESERVED[3]])
    D.check_sheets(CFG, [RESERVED[3]], allow_reserved=True)


def test_dev_inputs(tmp_path, monkeypatch):
    monkeypatch.delenv("LANDSLIDE_DATA_DIR", raising=False)
    paths = Paths(root=tmp_path)
    paths.derived.mkdir(parents=True)
    x0, y0 = -600_000.4, -1_150_000.12
    rows = [("90-00-02", True, False, False), ("90-00-01", True, False, True), ("90-00-03", False, False, False),
            (RESERVED[0], False, True, True)]
    sh = gpd.GeoDataFrame([{"sheet": s, "is_stage1": a, "is_stage2": b, "flysch": f,
                            "geometry": box(x0 + 3000 * i, y0 - 2000, x0 + 3000 * i + 2000, y0)}
                           for i, (s, a, b, f) in enumerate(rows)], crs="EPSG:5514")
    sh.to_parquet(paths.sheets_parquet)
    gpd.GeoDataFrame({"objectid": [1], "eligible": [True], "sheet": ["90-00-01"],
                      "geometry": [box(x0, y0 - 10, x0 + 10, y0)]}, crs="EPSG:5514").to_parquet(paths.polygons_parquet)
    inp = D.dev_inputs(CFG, paths, ["90-00-02", "90-00-01"])
    assert inp.sheet_ids == ["90-00-01", "90-00-02"] and inp.flysch_of() == {"90-00-01": True, "90-00-02": False}
    assert len(inp.polygons) == 1 and inp.dtm_path("90-00-01") == paths.dtm("90-00-01")
    with pytest.raises(ValueError, match="reserved"):
        D.dev_inputs(CFG, paths, ["90-00-01", RESERVED[0]])
    with pytest.raises(ValueError, match="stage-1"):
        D.dev_inputs(CFG, paths, ["90-00-03"])
    with pytest.raises(ValueError, match="unknown"):
        D.dev_inputs(CFG, paths, ["99-99-99"])


# ======================================================================================================================
# Scoring
# ======================================================================================================================


def toy_inputs(tmp_path, cfg, names=("90-00-03", "90-00-04")):
    rows = []
    zs = {}
    for k, name in enumerate(names):
        row, grid, geom, z = _toy_sheet(cfg, seed=4 + k)
        row = {**row, "sheet": name}
        write_tif(tmp_path / f"{name}.tif", z.astype(np.float32), row)
        rows.append(row)
        zs[name] = z.astype(np.float32).astype(np.float64)
    inputs = S2.Inputs(sheets=pd.DataFrame(rows), polygons=pd.DataFrame(columns=["objectid", "eligible", "sheet",
                                                                                  "geometry"]),
                       dtm_path=lambda s: tmp_path / f"{s}.tif", susc_path=lambda s: tmp_path / "absent.tif")
    return inputs, zs


def test_score_sheets_equals_the_stage2_scorer(tmp_path, monkeypatch):
    cfg = toy_cfg()
    inputs, zs = toy_inputs(tmp_path, cfg)
    models = {"A": _seed_models(cfg, seeds=(0, 1)), "B": _seed_models(cfg, seeds=(5,))}
    calls = []
    real = D.full_channels
    monkeypatch.setattr(D, "full_channels", lambda z, c, **kw: calls.append(1) or real(z, c, **kw))
    out = tmp_path / "scores"
    info = D.score_sheets(cfg, inputs, models, out, tag="h1")
    assert len(calls) == 2  # the terrain channels once per sheet, shared by both scorers
    for sheet, z in zs.items():
        assert info["sheets"][sheet]["status"] == "done"
        p = S2.stage2_params(cfg)
        terrain = full_channels(z, cfg)
        lat = S2.build_lattice(sheet, inputs.sheets.set_index("sheet").loc[sheet, "geometry"],
                               S2.read_sheet(inputs, sheet, cfg, with_susc=False).grid, np.isfinite(z),
                               terrain[0], None, p)
        for k, ms in models.items():
            d = S2.load_npz(D.scores_file(out, k, sheet))
            assert np.array_equal(d["row"], lat.row) and np.array_equal(d["col"], lat.col)
            want = S2.cnn_window_probs(ms, terrain, z, lat.row, lat.col, cfg)
            np.testing.assert_allclose(d["probs"], want, rtol=0, atol=1e-6)
            assert np.array_equal(d["score"], d["probs"].mean(axis=0)) and d["seeds"].tolist() == [m.seed for m in ms]
    lats = D.load_lattices(out, "A", list(zs))
    assert list(lats["90-00-03"].columns) == ["row", "col", "x", "y", "score"]

    # resumable: nothing to do; a changed tag or a new scorer is scored again (terrain computed once more per sheet)
    assert all(v["status"] == "skipped" for v in D.score_sheets(cfg, inputs, models, out, tag="h1")["sheets"].values())
    calls.clear()
    info = D.score_sheets(cfg, inputs, {**models, "C": _seed_models(cfg, seeds=(2,))}, out, tag="h1")
    assert len(calls) == 2 and set(info["sheets"]["90-00-03"]["scorers"]) == {"C"}
    info = D.score_sheets(cfg, inputs, models, out, tag="h2")
    assert set(info["sheets"]["90-00-04"]["scorers"]) == {"A", "B"}


def test_score_sheets_refuses_reserved_sheets(tmp_path):
    cfg = toy_cfg()
    inputs, _ = toy_inputs(tmp_path, cfg, names=(RESERVED[0],))
    models = {"A": _seed_models(cfg, seeds=(0,))}
    with pytest.raises(ValueError, match="reserved"):
        D.score_sheets(cfg, inputs, models, tmp_path / "s")
    assert not (tmp_path / "s").exists()
    info = D.score_sheets(cfg, inputs, models, tmp_path / "s", allow_reserved=True)  # Night 3 only
    assert info["sheets"][RESERVED[0]]["status"] == "done"


# ======================================================================================================================
# Evaluation
# ======================================================================================================================


def brute_p_at_r50(det: pd.DataFrame, counts: dict[str, int], n_targets: dict[str, int],
                   target_sheet: dict[int, str]) -> float:
    """Resample by physically repeating each sheet's detections (a TP belongs to its target's sheet), then lower the
    threshold through the distinct scores: precision at the highest threshold where recall reaches 0.5; 0 if it
    never does."""
    rows = []
    for r in det.itertuples():
        unit = target_sheet[int(r.target_objectid)] if r.outcome == "tp" else r.sheet
        rows += [(r.score, r.outcome)] * counts.get(unit, 0)
    nt = sum(counts.get(s, 0) * n for s, n in n_targets.items())
    for thr in sorted({s for s, _ in rows}, reverse=True):
        tp = sum(1 for s, o in rows if s >= thr and o == "tp")
        fp = sum(1 for s, o in rows if s >= thr and o == "fp")
        if nt and tp / nt >= 0.5:
            return tp / (tp + fp)
    return 0.0


def hand_lattices():
    good = {"90-00-01": lattice_frame([100, 100, 400, 900, 700], [100, 400, 400, 900, 700],
                                      [0.9, 0.5, 0.8, 0.7, 0.3]),
            "90-00-02": lattice_frame([100, 900], [5100, 5900], [0.85, 0.6])}
    worse = {"90-00-01": lattice_frame([100, 100, 400, 900, 700], [100, 400, 400, 900, 700],
                                       [0.2, 0.5, 0.8, 0.95, 0.3]),
             "90-00-02": lattice_frame([100, 900], [5100, 5900], [0.4, 0.9])}
    # no TP on sheet 2: a resample of sheet 2 alone never reaches 50 % recall
    mixed = {"90-00-01": lattice_frame([100, 100, 900], [100, 400, 900], [0.9, 0.5, 0.7]),
             "90-00-02": lattice_frame([900], [5900], [0.6])}
    return {"good": good, "worse": worse, "mixed": mixed}


def test_evaluate_pooled_and_bootstrap():
    inp = _inputs_two_sheets()
    res = D.evaluate(CFG, inp, hand_lattices())
    g = res["good"]
    # targets 11, 12, 13 (sheet 1) and 21 (sheet 2); TP at 0.9 (11) and 0.85 (21): recall 0.5 with precision 1
    assert g.record["estimate"] == 1.0 and g.record["reached"] and g.record["n"]["targets"] == 4
    assert g.record["by_stratum"]["flysch"]["n"]["targets"] == 3 and g.record["n_windows"] == 7
    ref = S2.evaluate_scorer(CFG, "good", hand_lattices()["good"], inp)
    assert g.record["estimate"] == ref.pooled.precision_at_recall
    assert g.boot.n_replicates == 2000 and g.boot.ci_low <= g.boot.estimate <= g.boot.ci_high

    # every replicate equals an independent brute-force resample (a sample of them)
    from landslide.evaluate import _draws
    from landslide.metrics import bootstrap_spec
    draws = _draws(np.array(sorted(inp.sheet_ids)), bootstrap_spec(CFG))
    n_t = {"90-00-01": 3, "90-00-02": 1}
    tsheet = {11: "90-00-01", 12: "90-00-01", 13: "90-00-01", 21: "90-00-02"}
    for name in ("good", "worse", "mixed"):
        det = res[name].detections
        for b in range(0, 2000, 97):
            counts = dict(zip(draws.labels.tolist(), draws.counts[b].tolist()))
            assert res[name].boot.replicates[b] == pytest.approx(brute_p_at_r50(det, counts, n_t, tsheet)), (name, b)
    # "mixed": replicates that draw sheet 2 twice never reach 50 % recall -> precision 0, kept (not dropped)
    m = res["mixed"]
    assert m.record["estimate"] == 0.5  # TP 11 (0.9), FP (0.7), FP on sheet 2 (0.6), TP 12 (0.5): 2 of 4
    k2 = draws.labels.tolist().index("90-00-02")
    twice = draws.counts[:, k2] == 2
    assert twice.any() and (m.boot.replicates[twice] == 0).all()
    assert m.boot.n_degenerate == 0 and m.record["sheet_ci"]["n_not_reached"] == int(twice.sum())


def test_difference_on_shared_draws():
    inp = _inputs_two_sheets()
    res = D.evaluate(CFG, inp, hand_lattices())
    d = D.difference(res, "good", "worse")
    assert d["estimate"] == pytest.approx(res["good"].record["estimate"] - res["worse"].record["estimate"])
    assert res["good"].boot.draws_key == res["worse"].boot.draws_key
    same = D.difference({"a": res["good"], "b": res["good"]}, "a", "b")
    assert same["estimate"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0


def test_evaluate_refuses_reserved_sheets():
    inp = _inputs_two_sheets()
    inp.sheets = inp.sheets.assign(sheet=[RESERVED[0], "90-00-02"])
    with pytest.raises(ValueError, match="reserved"):
        D.evaluate(CFG, inp, {})
