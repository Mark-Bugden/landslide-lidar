"""Tests for `landslide.improve.dataset` on the P1-09 synthetic world: `sample_rows` reproduces the replication's
`build_samples` with the replication's settings; D1's switches (stored square, every polygon, background = matched
positives) do what they say; crops of a stored patch equal the 150 px patches at the shifted corners; the storage
order; the extraction; and one `needs_data` run of `verify_d1` on the built dataset."""

from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from landslide import patches as P
from landslide import sampling as S
from landslide.channels import channel_params, patch_channels
from landslide.improve import dataset as D
from landslide.improve.config import load_improve_config
from landslide.improve.paths import ImprovePaths
from sampling_synth import make_world
from terrain_synth import synthetic_dtm

ICFG = load_improve_config()


@pytest.fixture(scope="module")
def world():
    inputs, cfg = make_world()
    return inputs, cfg


@pytest.fixture(scope="module")
def d1(world):
    inputs, cfg = world
    cfg_store = D.stored_config(cfg, ICFG)
    res = D.sample_rows(cfg_store, inputs, slope_half_px=cfg["patch"]["px"] // 2, select="all",
                        background="positives")
    return cfg_store, res


def test_sample_rows_is_build_samples_with_the_replication_settings(world):
    inputs, cfg = world
    ref = S.build_samples(cfg, inputs)
    got = D.sample_rows(cfg, inputs)
    pd.testing.assert_frame_equal(got.samples, ref.samples, check_exact=True)
    s = {k: v for k, v in got.summary.items() if k != "selection"}
    assert json.dumps(s, sort_keys=True) == json.dumps(ref.summary, sort_keys=True)


def test_stored_config_changes_only_the_patch_and_budgets(world):
    _, cfg = world
    st = D.stored_config(cfg, ICFG)
    assert st["patch"] == {"px": 166, "size_m": 332.0} and cfg["patch"]["px"] == 150
    assert st["sampling"]["max_pos"] == st["sampling"]["max_neg"] == D.NO_CAP
    rest = lambda c: {k: v for k, v in c.items() if k not in ("patch", "sampling")}   # noqa: E731
    assert rest(st) == rest(cfg)
    bad = copy.deepcopy(ICFG)
    bad["datasets"]["D1"]["stored_px"] = 151
    with pytest.raises(ValueError):
        D.stored_config(cfg, bad)


def test_d1_switches(world, d1):
    inputs, cfg = world
    cfg_store, res = d1
    smp = res.samples
    poly = res.polygons
    assert poly["taken"].to_numpy().tolist() == (poly["k"] >= 1).tolist()          # every feasible polygon
    n_pos = int((smp["label"] == 1).sum())
    assert int((smp["source"] == "background").sum()) == n_pos > 0                  # background = positives
    assert res.summary["selection"] == {"rule": "all", "slope_window_px": 150, "patch_px": 166,
                                        "background_rule": "positives"}
    S.check_samples(cfg_store, smp, inputs, recheck_dtm=False)                       # stored 332 m squares
    S.recheck_windows(cfg, smp, inputs)                                              # 150 px slope means
    # The stored square is stricter than the replication's: fewer feasible polygons, never more.
    ref = S.build_samples(cfg, inputs)
    assert int((poly["n_feasible"] > 0).sum()) <= int((ref.polygons["n_feasible"] > 0).sum())


def test_background_is_the_head_of_the_replication_draw(world, d1):
    """Truncating the draw to the matched positives equals drawing with that target."""
    inputs, _ = world
    cfg_store, res = d1
    n = int((res.match.neg >= 0).sum())
    cfg_n = copy.deepcopy(cfg_store)
    cfg_n["stage2"]["background_n"] = n
    half = 75
    direct = D.sample_rows(cfg_n, inputs, slope_half_px=half, select="all", background="config")
    pd.testing.assert_frame_equal(direct.samples, res.samples, check_exact=True)


def test_crops_equal_the_patches_at_shifted_corners(world):
    _, cfg = world
    cfg_store = D.stored_config(cfg, ICFG)
    names = channel_params(cfg).names
    z = synthetic_dtm((420, 420), seed=3, border=False, holes=False)   # every window fully valid
    r, c = 210, 207
    stored = patch_channels(z, r, c, cfg_store)
    assert stored.shape == (7, 166, 166)
    for off_r, off_c in ((8, 8), (0, 16), (13, 2)):
        got = D.crop(stored, off_r, off_c, 150, names)
        want = patch_channels(z, r + off_r - 8, c + off_c - 8, cfg)
        assert np.max(np.abs(got - want)) < 1e-9, (off_r, off_c)
    with pytest.raises(ValueError):
        D.crop(stored, 17, 0, 150, names)
    assert D.centre_offset(166, 150) == 8


def _splits_for(smp: pd.DataFrame) -> dict:
    """Synthetic split lists: one fold per sheet, each block in the inner validation of one or two runs."""
    sheets = sorted(smp["sheet"].unique())
    blocks = sorted(smp["block"].unique())
    runs = ["final", "outer_0", "outer_1"]
    return {"outer_folds": {str(i): {"sheets": [s]} for i, s in enumerate(sheets)},
            "blocks": {b: {} for b in blocks},
            "inner_val": {r: [b for j, b in enumerate(blocks) if (j + i) % 2 == 0] for i, r in enumerate(runs)}}


def test_storage_order(d1):
    _, res = d1
    smp = res.samples
    splits = _splits_for(smp)
    out = D.storage_order(smp, splits, ICFG)
    f = out["sheet"].map(D.sheet_folds(splits)).to_numpy()
    assert (np.diff(f) >= 0).all() and (out["id"].to_numpy() == np.arange(len(out))).all()
    k = out["block"].map(D.inner_val_key(splits)).to_numpy()
    assert (np.diff(k)[f[1:] == f[:-1]] >= 0).all()                                  # grouped within a fold
    key = ["sheet", "row", "col", "source", "pair_id"]
    pd.testing.assert_frame_equal(out[key].sort_values(key).reset_index(drop=True),
                                  smp[key].sort_values(key).reset_index(drop=True))
    pd.testing.assert_frame_equal(D.storage_order(smp, splits, ICFG), out)            # deterministic
    shuffled = smp.sample(frac=1.0, random_state=0).reset_index(drop=True)
    pd.testing.assert_frame_equal(D.storage_order(shuffled, splits, ICFG), out)       # independent of input order
    pd.testing.assert_frame_equal(D.storage_order(out, splits, ICFG), out)            # idempotent
    bad = copy.deepcopy(splits)
    bad["outer_folds"] = {"0": {"sheets": [sorted(smp["sheet"].unique())[0]]}}
    with pytest.raises(ValueError, match="outer fold"):
        D.storage_order(smp, bad, ICFG)


def test_canonical_order_is_the_assemble_order(d1):
    _, res = d1
    assert (D.canonical_order(res.samples) == np.arange(len(res.samples))).all()


def test_extract_d1(world, d1):
    inputs, cfg = world
    cfg_store, res = d1
    smp = res.samples.iloc[:40].reset_index(drop=True)
    smp["id"] = np.arange(len(smp))

    def open_window(sheet, rows, cols):
        z = inputs.read_dtm(sheet).z
        return P.SheetWindow(sheet=sheet, z=z, susc=np.zeros(z.shape, dtype=np.uint8))

    out = np.zeros((len(smp), 7, 166, 166), dtype=np.float16)
    ext = D.extract_d1(cfg_store, 150, smp, open_window, out, workers=2)
    assert np.isfinite(out.astype(np.float32)).all() and np.abs(out).max() > 0
    assert ext.info["max_slope_mean_diff_deg"] < P.SLOPE_MEAN_TOL
    # the stored patch is the 166 px patch; its centre crop gives the 150 px statistics
    i = 7
    z = inputs.read_dtm(smp.at[i, "sheet"]).z
    ch = patch_channels(z, int(smp.at[i, "row"]), int(smp.at[i, "col"]), cfg_store)
    assert np.array_equal(P.to_float16(ch).view(np.uint16), out[i].view(np.uint16))
    assert abs(ext.stats.at[i, "slope_mean"] - smp.at[i, "slope_mean"]) < 1e-9


@pytest.mark.needs_data
@pytest.mark.skipif(not (ImprovePaths().d1 / P.BUILD_INFO_NAME).is_file(), reason="D1 is not built")
def test_built_d1_verifies():
    import geopandas as gpd

    from landslide.config import load_config
    from landslide.sheets import grid_origin

    ip = ImprovePaths()
    base = load_config()
    cfg_store = D.stored_config(base, ICFG)
    sheets = gpd.read_parquet(ip.base.sheets_parquet)
    sh = sheets.set_index("sheet")
    meta = P.read_meta(ip.d1 / "meta.csv")
    pick = sorted(set(meta["sheet"]))
    sources = {s: P.SheetSource(sheet=s, dtm_path=ip.base.raw / str(sh.loc[s, "dtm_path"]),
                                susc_path=ip.base.susceptibility(s),
                                grid=S.grid_of_sheet(sh.loc[s], 2.0, grid_origin(base))) for s in pick}
    splits = json.loads(ip.splits_json.read_text(encoding="utf-8"))
    info = json.loads((ip.d1 / P.BUILD_INFO_NAME).read_text(encoding="utf-8"))
    checks = D.verify_d1(cfg_store, base, ip.d1 / "patches.npy", ip.d1 / "meta.csv", sheets, sources,
                         splits, build_info=info, n_check=10, full_hash=False)
    assert not P.failures(checks), [c.line() for c in P.failures(checks)]
