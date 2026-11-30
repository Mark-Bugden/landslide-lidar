"""Tests for `landslide.improve.train` and `landslide.improve.units` on synthetic data only (no real patch is read).

The central test trains the same synthetic unit with the replication's `landslide.train.train_unit` and with the
improvement trainer under R0's recipe (quarter-epoch logging on) and requires identical outputs: the synthetic
counterpart of I-03's regression test (`scripts/regress_r0.py`). The trainings run on the GPU when there is one and
on the CPU otherwise.
"""

from __future__ import annotations

import copy
import json
import math
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before anything starts CUDA

import numpy as np
import pandas as pd
import pytest
import torch

import improve_synth as SY
from landslide import train as RT
from landslide.improve import train as T
from landslide.improve import units as U
from landslide.improve.config import resolve
from landslide.improve.regression import compare_runs
from landslide.paths import Paths

DEV = "cuda" if torch.cuda.is_available() else "cpu"
REP_COLS = ["epoch", "lr", "train_loss", "train_auc", "val_loss", "val_auc"]


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    d = tmp_path_factory.mktemp("weights")
    return {"resnet18": SY.fake_weights(d / "r18.pth"), "resnet34": SY.fake_weights(d / "r34.pth", "resnet34")}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return SY.protocol_world(tmp_path_factory.mktemp("d1"))


@pytest.fixture()
def cfgs():
    return SY.improve_cfg(), SY.base_cfg()


def spec_for(name, world, icfg, run="outer_0", seed=0, with_test=False, keep=None):
    splits, d1, d0 = world
    return U.protocol_unit(name, run, seed, icfg, splits=splits, d1=d1, d0=d0, with_test=with_test, keep=keep)


def train(spec, cfgs, out, weights, **kw):
    icfg, base = cfgs
    kw.setdefault("show_progress", False)
    return T.train_unit(spec, icfg, base, out, weights_path=weights[spec.recipe["arch"]], device=DEV, **kw)


# ======================================================================================================================
# Step plans, recipes, draws
# ======================================================================================================================


def test_step_plan_r0_is_the_replication_schedule(cfgs):
    icfg, base = cfgs
    r0 = resolve(icfg, "R0")
    st = T.step_plan(r0, 0.25, 46)
    ref = RT.LRSchedule.from_cfg(base, 46)
    assert (st.warmup, st.total) == (ref.warmup_steps, ref.total_steps)
    assert st.checks == tuple(46 * j for j in range(1, 41))  # epoch ends
    assert set(st.checks) <= set(st.logs) and len(st.logs) == 160
    assert st.logs[:5] == (11, 23, 34, 46, 57)  # floor(j x 0.25 x 46)


def test_step_plan_s1_quarter_epochs(cfgs):
    s1 = resolve(cfgs[0], "S1")
    st = T.step_plan(s1, 0.25, 555)
    assert st.warmup == 277 and st.total == 12 * 555
    assert st.checks == tuple(math.floor(j * 0.25 * 555) for j in range(1, 49)) == st.logs


def test_step_plan_rejects_bad_plans(cfgs):
    s1 = resolve(cfgs[0], "S1")
    with pytest.raises(ValueError, match="too few"):
        T.step_plan(s1, 0.25, 2)  # floor(0.25 x 2) = 0: no step for the first check
    with pytest.raises(ValueError, match="whole number"):
        T.step_plan({**s1, "check_every_epochs": 0.35}, 0.25, 100)


def test_check_recipe(cfgs):
    icfg = cfgs[0]
    a1 = resolve(icfg, "A1")
    T.check_recipe(a1, icfg, 166, 150)
    with pytest.raises(ValueError, match="translate_px"):
        T.check_recipe(a1, icfg, 160, 150)
    with pytest.raises(ValueError, match="uniform"):
        T.check_recipe({**resolve(icfg, "R0"), "sampling": "stratum_sqrt"}, icfg, 150, 150)
    with pytest.raises(ValueError, match="sampling"):
        T.check_recipe({**a1, "sampling": "balanced"}, icfg, 166, 150)
    with pytest.raises(KeyError):
        T.check_recipe({**a1, "extra": 1}, icfg, 166, 150)


def test_stratum_sqrt_shares():
    strata = np.array(["A"] * 900 + ["B"] * 100)
    rows = np.arange(1000)
    p = T.stratum_sqrt_probs(rows, strata)
    assert p.sum() == pytest.approx(1.0)
    share_a = p[:900].sum()
    assert share_a == pytest.approx(30 / (30 + 10))  # sqrt(900) : sqrt(100)


def test_same_seed_same_batches_across_recipes(world, cfgs):
    icfg, base = cfgs
    srcs = {}
    for name in ("S1", "W1", "A1", "P1"):
        spec = spec_for(name, world, icfg)
        srcs[name] = T.StreamSource(spec.train, 64, SY.PX, 6, spec.recipe, icfg, 0, torch.device("cpu"))
    seqs = {n: s.draw() for n, s in srcs.items()}
    assert np.array_equal(seqs["S1"], seqs["W1"]) and np.array_equal(seqs["S1"], seqs["A1"])
    assert not np.array_equal(np.sort(seqs["S1"]), np.sort(seqs["P1"]))  # P1 draws with repeats
    d4s = {n: s.rng_d4.integers(0, 8, size=10) for n, s in srcs.items()}
    assert np.array_equal(d4s["S1"], d4s["A1"])


# ======================================================================================================================
# Rows and the reserved sheets
# ======================================================================================================================


def test_protocol_rows(world):
    splits, (_, m1), _ = world
    tr, iv, te = U.protocol_rows(m1, splits, "outer_0")
    fold = m1["block"].map(U.block_folds(splits)).to_numpy()
    inner = m1["block"].isin(splits["inner_val"]["outer_0"]).to_numpy()
    assert np.array_equal(te, np.flatnonzero(fold == 0))
    assert np.array_equal(iv, np.flatnonzero(inner))
    assert np.array_equal(tr, np.flatnonzero((fold != 0) & ~inner))
    tr_f, iv_f, te_f = U.protocol_rows(m1, splits, "final")
    assert len(te_f) == 0 and len(tr_f) + len(iv_f) == len(m1)


def test_rows_on_reserved_sheets_are_refused(world):
    splits, (_, m1), _ = world
    bad = m1.copy()
    bad.loc[5, "sheet"] = "R-1"
    with pytest.raises(ValueError, match="reserved"):
        U.protocol_rows(bad, splits, "outer_0")
    bad.loc[5, "sheet"] = "X-9"
    with pytest.raises(ValueError, match="stage-1"):
        U.protocol_rows(bad, splits, "outer_0")


def test_every_configuration_evaluates_on_d1(world, cfgs):
    icfg = cfgs[0]
    splits, (p1, m1), _ = world
    _, iv, _ = U.protocol_rows(m1, splits, "outer_0")
    for name in ("R0", "S1", "B1"):
        spec = spec_for(name, world, icfg)
        assert spec.val.name == "D1" and np.array_equal(spec.val.rows, iv)
    assert spec_for("R0", world, icfg).train.name == "D0"
    kinds = spec_for("S1", world, icfg).val.kinds
    assert set(kinds) == {U.POSITIVE, U.MATCHED, U.BACKGROUND}


# ======================================================================================================================
# The synthetic regression: R0 equals the replication's trainer
# ======================================================================================================================


def test_r0_reproduces_the_replication_trainer(cfgs, weights, tmp_path, monkeypatch):
    monkeypatch.delenv("LANDSLIDE_DATA_DIR", raising=False)
    icfg, base = cfgs
    meta, splits, x = SY.replication_world()
    paths = Paths(root=tmp_path / "rep")
    RT.train_unit("a_f0", 0, base, paths, data=x, meta=meta, splits=splits, weights_path=weights["resnet18"],
                  device=DEV, epoch_limit=3, show_progress=False)
    ref = paths.run_dir("a_f0", 0)

    spec = U.replication_unit("a_f0", 0, icfg, data=x, meta=meta, splits=splits)
    out = tmp_path / "new"
    res = train(spec, cfgs, out, weights, check_limit=3)
    assert res["status"] == "done" and res["stop_reason"] == "check_limit"

    h_ref, h_new = pd.read_csv(ref / "history.csv"), pd.read_csv(out / "history.csv")
    assert len(h_ref) == len(h_new) == 3
    for c in REP_COLS:
        assert h_ref[c].to_numpy(dtype=np.float64).tolist() == h_new[c].to_numpy(dtype=np.float64).tolist(), c
    log = pd.read_csv(out / "inner_log.csv")  # quarter-epoch logging ran in between, and changed nothing
    assert len(log) > len(h_new) and (log["check"] > 0).sum() == 3
    for f in ("preds_val.csv", "preds_test.csv"):
        assert (ref / f).read_bytes() == (out / f).read_bytes(), f
    n_ref, n_new = (json.loads((d / "norm.json").read_text(encoding="utf-8")) for d in (ref, out))
    assert (n_ref["mean"], n_ref["std"]) == (n_new["mean"], n_new["std"])
    b_ref, b_new = (torch.load(d / "best.pt", weights_only=True) for d in (ref, out))
    assert b_ref["state_dict"].keys() == b_new["state_dict"].keys()
    assert all(torch.equal(b_ref["state_dict"][k], b_new["state_dict"][k]) for k in b_ref["state_dict"])
    assert (b_ref["epoch"], b_ref["val_auc"]) == (b_new["check"], b_new["val_auc"])
    d_ref = json.loads((ref / "done.json").read_text(encoding="utf-8"))
    assert (d_ref["best_epoch"], d_ref["best_val_auc"], d_ref["epochs_run"]) == (
        res["best_check"], res["best_val_auc"], res["checks_run"])
    assert (d_ref["n_train"], d_ref["n_val"], d_ref["n_test"]) == (res["n_train"], res["n_val"], res["n_test"]["test"])
    cmp = compare_runs(ref, out)  # the comparison scripts/regress_r0.py makes on the real unit
    assert cmp["pass"], cmp

    # and the comparison does catch a difference
    pd.read_csv(out / "history.csv").assign(val_auc=lambda h: h["val_auc"] + 1e-12).to_csv(
        out / "history.csv", index=False)
    cmp = compare_runs(ref, out)
    assert not cmp["pass"] and not cmp["checks"]["history"]["ok"] and cmp["checks"]["best.pt"]["ok"]


# ======================================================================================================================
# Protocol units
# ======================================================================================================================


def test_r0_protocol_unit(world, cfgs, weights, tmp_path):
    icfg, _ = cfgs
    spec = spec_for("R0", world, icfg)
    res = train(spec, cfgs, tmp_path / "r0", weights, check_limit=2)
    d = tmp_path / "r0"
    hist, log = pd.read_csv(d / "history.csv"), pd.read_csv(d / "inner_log.csv")
    spe = len(spec.train) // 64
    assert hist["step"].tolist() == [spe, 2 * spe] and hist["epoch"].tolist() == [1.0, 2.0]
    assert log["step"].tolist() == list(T.step_plan(spec.recipe, 0.25, spe).logs[:len(log)])
    assert np.isfinite(hist[["val_auc", "matched_pair_auc", "background_auc", "selection_score"]].to_numpy()).all()
    row = hist.iloc[res["best_check"] - 1]
    assert res["best_selection_score"] == pytest.approx((row["matched_pair_auc"] + row["background_auc"]) / 2)
    pv = pd.read_csv(d / "preds_val.csv")
    assert np.array_equal(pv["id"], spec.val.ids) and res["val_dataset"] == "D1" and res["train_dataset"] == "D0"
    norm = json.loads((d / "norm.json").read_text(encoding="utf-8"))
    x0 = world[2][0][spec.train.rows].astype(np.float64)
    np.testing.assert_allclose(norm["mean"], x0.mean(axis=(0, 2, 3)), rtol=1e-12)


@pytest.mark.parametrize("name", ["S1", "W1", "A1", "B1", "P1"])
def test_d1_configurations_run(name, world, cfgs, weights, tmp_path):
    icfg, _ = cfgs
    spec = spec_for(name, world, icfg)
    res = train(spec, cfgs, tmp_path / name, weights, check_limit=3, norm_cache=tmp_path / "norm")
    assert res["status"] == "done" and res["checks_run"] == 3 and res["stop_reason"] == "check_limit"
    hist = pd.read_csv(tmp_path / name / "history.csv")
    st = T.step_plan(spec.recipe, 0.25, len(spec.train) // 64)
    assert hist["step"].tolist() == list(st.checks[:3]) and hist["epoch"].tolist() == [0.25, 0.5, 0.75]
    assert hist["lr"].tolist() == [T.LRSchedule(spec.recipe["lr"], st.warmup, st.total)(s - 1) for s in st.checks[:3]]
    b = torch.load(tmp_path / name / "best.pt", weights_only=True)
    assert b["arch"] == spec.recipe["arch"] and b["recipe"] == spec.recipe


def test_d1_norm_is_the_centre_crop_statistics(world, cfgs, weights, tmp_path):
    icfg, _ = cfgs
    spec = spec_for("S1", world, icfg)
    mean, std, cached = T.cached_norm(spec.train, SY.PX, 6, torch.device("cpu"), tmp_path)
    assert not cached
    x = np.load(world[1][0])[np.sort(spec.train.rows)]
    from landslide.improve.crops import t_crop
    off = (SY.STORED - SY.PX) // 2
    xc = t_crop(torch.from_numpy(x), off, off, SY.PX, 6).numpy().astype(np.float64)
    np.testing.assert_allclose(mean, xc.mean(axis=(0, 2, 3)), rtol=1e-10)
    np.testing.assert_allclose(std, xc.std(axis=(0, 2, 3)), rtol=1e-9)
    m2, s2, cached2 = T.cached_norm(spec.train, SY.PX, 6, torch.device("cpu"), tmp_path)
    assert cached2 and np.array_equal(m2, mean) and np.array_equal(s2, std)


def test_d1_training_is_deterministic(world, cfgs, weights, tmp_path):
    icfg, _ = cfgs
    dirs = []
    for k, seed in enumerate((0, 0, 1)):
        out = tmp_path / f"run{k}"
        train(spec_for("A2", world, icfg, seed=seed), cfgs, out, weights, check_limit=2)
        dirs.append(out)
    a, b, c = (pd.read_csv(d / "inner_log.csv").drop(columns=["train_seconds", "eval_seconds"]) for d in dirs)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert not a.equals(c)
    assert (dirs[0] / "preds_val.csv").read_bytes() == (dirs[1] / "preds_val.csv").read_bytes()
    sa, sb = (torch.load(d / "best.pt", weights_only=True)["state_dict"] for d in dirs[:2])
    assert all(torch.equal(sa[k], sb[k]) for k in sa)


def test_early_stopping_counts_checks(world, cfgs, weights, tmp_path, monkeypatch):
    icfg, _ = cfgs
    icfg["configurations"][2]["overrides"]["patience_checks"] = 3  # S1
    script = iter([0.50, 0.80, 0.80, 0.70, 0.79, 0.60, 0.99])  # best check 2 (tie at 3); stop after check 5
    seen = {}
    real = T.inner_metrics

    def scripted(logits, y, kind):
        m = real(logits, y, kind)
        return {**m, "val_auc": next(script)}

    orig_update = RT.EarlyStopping.update

    def spy(self, j, v):
        improved = orig_update(self, j, v)
        seen[j] = improved
        return improved

    monkeypatch.setattr(T, "inner_metrics", scripted)
    monkeypatch.setattr(RT.EarlyStopping, "update", spy)
    spec = spec_for("S1", world, icfg)
    assert spec.recipe["patience_checks"] == 3
    res = train(spec, cfgs, tmp_path / "es", weights)
    assert res["stop_reason"] == "early_stopping" and res["checks_run"] == 5
    assert (res["best_check"], res["best_val_auc"]) == (2, 0.80)
    assert seen == {1: True, 2: True, 3: False, 4: False, 5: False}
    assert torch.load(tmp_path / "es" / "best.pt", weights_only=True)["check"] == 2


def test_test_predictions_are_written_not_scored(world, cfgs, weights, tmp_path):
    icfg, _ = cfgs
    spec = spec_for("S1", world, icfg, with_test=True)
    splits, (_, m1), _ = world
    _, _, te = U.protocol_rows(m1, splits, "outer_0")
    res = train(spec, cfgs, tmp_path / "t", weights, check_limit=1)
    pt = pd.read_csv(tmp_path / "t" / "preds_test.csv")
    assert np.array_equal(pt["id"], m1["id"].to_numpy()[te]) and pt["prob"].between(0, 1).all()
    assert res["n_test"] == {"test": len(te)}
    assert not any("test" in k and k != "n_test" for k in res)  # no metric on the outer-test rows
    assert spec_for("S1", world, icfg, run="final", with_test=True).tests == {}


@pytest.mark.parametrize("name", ["R0", "W1"])  # D0 training on D1 crops; head dropout (the reload has no hook)
def test_test_predictions_added_later_equal_those_of_training(name, world, cfgs, weights, tmp_path):
    icfg, base = cfgs
    with_t = spec_for(name, world, icfg, with_test=True)
    train(with_t, cfgs, tmp_path / "a", weights, check_limit=2)
    train(spec_for(name, world, icfg), cfgs, tmp_path / "b", weights, check_limit=2)  # as Night 1 trains it
    done = (tmp_path / "b" / "done.json").read_bytes()
    assert not (tmp_path / "b" / "preds_test.csv").exists()
    rec = T.add_test_predictions(with_t, icfg, base, tmp_path / "b", device=DEV, show_progress=False)
    assert (tmp_path / "b" / "preds_test.csv").read_bytes() == (tmp_path / "a" / "preds_test.csv").read_bytes()
    assert rec["n_test"] == {"test": len(with_t.tests["test"])} and rec["unit"] == with_t.unit
    assert (tmp_path / "b" / "done.json").read_bytes() == done  # never changed
    assert json.loads((tmp_path / "b" / "tests_added.json").read_text(encoding="utf-8"))["n_test"] == rec["n_test"]


def test_test_predictions_refuse_another_unit(world, cfgs, weights, tmp_path):
    icfg, base = cfgs
    train(spec_for("S1", world, icfg), cfgs, tmp_path / "u", weights, check_limit=1)
    with pytest.raises(ValueError, match="does not describe"):  # another unit's rows
        T.add_test_predictions(spec_for("S1", world, icfg, run="outer_1", with_test=True), icfg, base,
                               tmp_path / "u", device=DEV)
    other = copy.deepcopy(icfg)
    other["runner"]["wall_clock_h"] = 7.0  # another improve config hash
    with pytest.raises(ValueError, match="improve_config_hash"):
        T.add_test_predictions(spec_for("S1", world, other, with_test=True), other, base, tmp_path / "u", device=DEV)
    with pytest.raises(ValueError, match="no test sets"):
        T.add_test_predictions(spec_for("S1", world, icfg), icfg, base, tmp_path / "u", device=DEV)
    assert not (tmp_path / "u" / "preds_test.csv").exists() and not (tmp_path / "u" / "tests_added.json").exists()


def test_interrupt_and_rerun(world, cfgs, weights, tmp_path):
    icfg, _ = cfgs
    spec = spec_for("S1", world, icfg)
    calls = []

    def stop_after_first_check():
        calls.append(1)
        return len(calls) >= 2  # asked before the first step (False), then after check 1 (True)

    out = tmp_path / "i"
    res = train(spec, cfgs, out, weights, should_stop=stop_after_first_check)
    assert res["status"] == "interrupted" and res["checks_completed"] == 1
    assert (out / "interrupted.json").exists() and not (out / "done.json").exists()
    res = train(spec, cfgs, out, weights, check_limit=1)
    assert res["status"] == "done" and not (out / "interrupted.json").exists()
    with pytest.raises(FileExistsError):
        train(spec, cfgs, out, weights)


def test_failure_writes_failed_json(world, cfgs, weights, tmp_path):
    icfg, _ = cfgs
    spec = spec_for("S1", world, icfg)
    bad = copy.deepcopy(spec.recipe)
    bad["translate_px"] = 20  # more than the stored margin
    spec = U.UnitSpec(spec.unit, spec.configuration, spec.run, spec.seed, bad, spec.train, spec.val)
    with pytest.raises(ValueError, match="translate_px"):
        train(spec, cfgs, tmp_path / "f", weights)
    assert "translate_px" in json.loads((tmp_path / "f" / "failed.json").read_text(encoding="utf-8"))["error"]
