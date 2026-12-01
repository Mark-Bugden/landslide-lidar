"""Tests for `landslide.improve.audit`: a clean night passes, and each kind of fault in a unit's records or in the
night summary is reported; plus the selection inputs it builds (hand-made unit directories, no training)."""

from __future__ import annotations

import json

import pandas as pd
import pytest
import torch

from landslide.improve import audit as A
from landslide.improve import selection as SEL
from landslide.improve.config import improve_hash, load_improve_config
from landslide.improve.runner import NightPlan, unit_name

ICFG = load_improve_config()
IHASH = improve_hash(ICFG)
VAL = [0.80, 0.83, 0.83, 0.82]  # the kept check is 2: the first maximum


def plan(with_test=False, night=1):
    return NightPlan(night=night, smoke=False, configurations=("R0", "S1"), runs=("outer_0", "outer_1"), seeds=(0,),
                     with_test=with_test)


def make_unit(runs, c, r, s, base=0.0, with_test=False):
    d = runs / unit_name(c, r, s)
    d.mkdir(parents=True)
    hist = pd.DataFrame({"check": range(1, 5), "val_auc": [v + base for v in VAL],
                         "matched_pair_auc": [0.70 + base + k / 100 for k in range(4)],
                         "background_auc": [0.90 + base + k / 100 for k in range(4)]})
    hist["selection_score"] = (hist["matched_pair_auc"] + hist["background_auc"]) / 2
    hist.to_csv(d / "history.csv", index=False)
    row = hist.iloc[1]
    done = {"unit": d.name, "configuration": c, "run": r, "seed": s, "improve_config_hash": IHASH,
            "protocol": "improve", "git_dirty": False, "git_commit": "abc", "stop_reason": "early_stopping",
            "checks_run": 4, "best_check": 2, "best_epoch": 2.0, "seconds": 10.0,
            **{k: float(row[col]) for k, col in A.METRICS.items()}}
    (d / "done.json").write_text(json.dumps(done), encoding="utf-8")
    torch.save({"check": 2, "selection_score": done["best_selection_score"], "improve_config_hash": IHASH,
                "configuration": c}, d / "best.pt")
    if with_test:
        (d / "preds_test.csv").write_text("id,prob\n", encoding="utf-8")
    return d, done


def night(tmp_path, with_test=False):
    runs = tmp_path / "runs"
    dones = {}
    for c, r, s in plan(with_test).units():
        _, dones[unit_name(c, r, s)] = make_unit(runs, c, r, s, base=0.01 if c == "S1" else 0.0, with_test=with_test)
    summary = {"night": 1, "smoke": False, "improve_config_hash": IHASH, "status": "finished", "missing_units": [],
               "missing_scores": [], "git_dirty": False,
               "units": {k: {"status": "done", **{m: v[m] for m in A.METRICS}} for k, v in dones.items()}}
    return runs, summary


def test_a_clean_night_passes_and_feeds_the_selection(tmp_path):
    runs, summary = night(tmp_path)
    out = A.audit_night(plan(), runs, IHASH, summary)
    assert out["problems"] == [] and len(out["units"]) == 4 and out["git_commits"] == ["abc"]
    score = A.selection_values(out["units"], "best_selection_score")
    assert set(score) == {"R0", "S1"} and set(score["R0"]) == set(score["S1"]) == {"outer_0_s0", "outer_1_s0"}
    means = SEL.unit_means(score)
    assert means["S1"] == pytest.approx(means["R0"] + 0.01)


def corrupt_done(d, **kw):
    done = json.loads((d / "done.json").read_text(encoding="utf-8"))
    done.update(kw)
    (d / "done.json").write_text(json.dumps(done), encoding="utf-8")


@pytest.mark.parametrize("fault,expect", [
    (lambda d: corrupt_done(d, improve_config_hash="0" * 64), "improve_config_hash"),
    (lambda d: corrupt_done(d, stop_reason="check_limit"), "stop reason"),  # a smoke test's unit
    (lambda d: corrupt_done(d, git_dirty=True), "git_dirty"),
    (lambda d: corrupt_done(d, best_check=3), "first check with the highest"),  # a tie keeps the earliest
    (lambda d: corrupt_done(d, best_selection_score=0.5), "kept row differs"),
    (lambda d: corrupt_done(d, best_matched_pair_auc=float("nan")), "non-finite"),
    (lambda d: (d / "failed.json").write_text("{}", encoding="utf-8"), "failed.json exists"),
    (lambda d: (d / "preds_test.csv").write_text("id,prob\n", encoding="utf-8"), "GI-3"),
    (lambda d: (d / "done.json").unlink(), "no done.json"),
    (lambda d: (d / "best.pt").unlink(), "no best.pt"),
])
def test_unit_faults_are_reported(tmp_path, fault, expect):
    runs, summary = night(tmp_path)
    fault(runs / "S1_outer_1_s0")
    out = A.audit_night(plan(), runs, IHASH, summary)
    assert out["problems"] and all(p.startswith("S1_outer_1_s0") for p in out["problems"])
    assert any(expect in p for p in out["problems"]), out["problems"]


def test_night2_needs_outer_test_predictions(tmp_path):
    runs, summary = night(tmp_path, with_test=True)
    assert A.audit_night(plan(with_test=True), runs, IHASH, summary)["problems"] == []
    (runs / "R0_outer_0_s0" / "preds_test.csv").unlink()
    probs = A.audit_night(plan(with_test=True), runs, IHASH, summary)["problems"]
    assert probs == ["R0_outer_0_s0: outer-test predictions (preds_test.csv) are missing"]


def test_summary_faults_are_reported(tmp_path):
    runs, summary = night(tmp_path)
    for k, v, expect in (("status", "stopped_at_cap", "status"), ("missing_units", ["R0_outer_0_s0"], "missing"),
                         ("improve_config_hash", "1" * 64, "improve_config_hash"), ("smoke", True, "smoke")):
        bad = {**summary, k: v}
        assert any(p.startswith("summary") and expect in p for p in A.audit_night(plan(), runs, IHASH, bad)["problems"])
    bad = json.loads(json.dumps(summary))
    bad["units"]["R0_outer_1_s0"]["best_val_auc"] = 0.1
    assert any("summary's" in p for p in A.audit_night(plan(), runs, IHASH, bad)["problems"])
    del bad["units"]["R0_outer_1_s0"]
    assert any("not in the summary" in p for p in A.audit_night(plan(), runs, IHASH, bad)["problems"])
    assert A.audit_night(plan(), runs, IHASH, None)["problems"] == ["no night 1 summary"]
