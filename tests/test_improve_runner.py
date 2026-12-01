"""Tests for `landslide.improve.runner`: the night plans and their gates, the smoke subset, and the runner's
orchestration (order, dev-sheet and reserved-sheet scoring, resume, the wall-clock cap, the summary) with a fake
backend; plus one end-to-end run of the real backend on synthetic data (no real patch is read)."""

from __future__ import annotations

import copy
import json
import os
import re

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before anything starts CUDA

import numpy as np
import pytest
import torch

import improve_synth as SY
from landslide import preflight as PF
from landslide.improve import runner as R
from landslide.improve.config import configuration_names, improve_hash, load_improve_config
from landslide.improve.paths import ImprovePaths
from landslide.paths import Paths
from landslide.runner import Deadline

ICFG = load_improve_config()
SPLITS = {"dev_sheets": {str(k): [f"D{k}-a", f"D{k}-b", f"D{k}-c"] for k in range(5)},
          "reserved": {"flysch": ["R-2", "R-1"], "nonflysch": ["R-3"]}}


@pytest.fixture()
def ipaths(tmp_path, monkeypatch):
    monkeypatch.delenv("LANDSLIDE_DATA_DIR", raising=False)
    return ImprovePaths(base=Paths(root=tmp_path))


def write(root, rel, obj):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj) if not isinstance(obj, str) else obj, encoding="utf-8")
    return p


# ======================================================================================================================
# Plans
# ======================================================================================================================


def test_night1_plan(ipaths):
    p = R.night_plan(ICFG, 1, False, ipaths, SPLITS)
    assert p.configurations == tuple(configuration_names(ICFG)) and p.runs == ("outer_0", "outer_1")
    assert p.seeds == (0,) and not p.with_test and not p.dev_sheets and not p.reserved_sheets
    assert len(p.units()) == 18 and p.units()[:2] == [("R0", "outer_0", 0), ("D1", "outer_0", 0)]
    assert p.check_limit is None and p.gate_files == ()
    s = R.night_plan(ICFG, 1, True, ipaths, SPLITS)
    assert s.runs == ("outer_0",) and s.check_limit == 2 and len(s.units()) == 9 and s.seeds == (0,)


def test_night2_needs_a_valid_shortlist(ipaths):
    root = ipaths.base.root
    with pytest.raises(R.PlanError, match="shortlist"):
        R.night_plan(ICFG, 2, False, ipaths, SPLITS)
    for bad in (["S1", "R0"], ["R0", "S1", "S1"], ["R0", "XX"], ["R0", "S1", "S2", "W1", "A1"]):
        write(root, ICFG["paths"]["shortlist"], {"shortlist": bad})
        with pytest.raises(R.PlanError):
            R.night_plan(ICFG, 2, False, ipaths, SPLITS)
    path = write(root, ICFG["paths"]["shortlist"], {"shortlist": ["R0", "W1", "S1", "B1"]})
    p = R.night_plan(ICFG, 2, False, ipaths, SPLITS)
    assert p.configurations == ("R0", "S1", "W1", "B1")  # list order
    assert p.runs == tuple(f"outer_{k}" for k in range(5)) and p.seeds == (1, 2) and p.with_test
    assert p.dev_sheets == {f"outer_{k}": tuple(SPLITS["dev_sheets"][str(k)]) for k in range(5)}
    assert len(p.units()) == 40 and p.gate_files == (path,)
    s = R.night_plan(ICFG, 2, True, ipaths, SPLITS)  # smoke: no shortlist file needed, one dev sheet
    assert s.configurations == ("R0", "S1") and s.dev_sheets == {"outer_0": ("D0-a",)}
    assert s.seeds == (1, 2) and s.with_test  # the night's seeds: trained with outer-test rows, 2-seed scoring


def test_night3_needs_selection_and_preregistration(ipaths):
    root = ipaths.base.root
    with pytest.raises(R.PlanError, match="selection"):
        R.night_plan(ICFG, 3, False, ipaths, SPLITS)
    write(root, ICFG["paths"]["selection"], {"chosen": "R0"})
    with pytest.raises(R.PlanError, match="no new model"):
        R.night_plan(ICFG, 3, False, ipaths, SPLITS)
    sel = write(root, ICFG["paths"]["selection"], {"chosen": "A1"})
    with pytest.raises(R.PlanError, match="pre-registered"):
        R.night_plan(ICFG, 3, False, ipaths, SPLITS)
    pre = write(root, ICFG["paths"]["final_preregistration"], "# final check\n")
    p = R.night_plan(ICFG, 3, False, ipaths, SPLITS)
    assert p.configurations == ("A1",) and p.runs == ("final",) and p.seeds == (0, 1, 2)
    assert p.reserved_sheets == ("R-1", "R-2", "R-3") and not p.dev_sheets and p.gate_files == (sel, pre)
    s = R.night_plan(ICFG, 3, True, ipaths, SPLITS)  # smoke: a dev sheet stands in, never a reserved sheet
    assert s.reserved_sheets == () and s.dev_sheets == {"final": ("D0-a",)} and s.seeds == (0, 1, 2)


def test_smoke_d1_rows_are_whole_chunks():
    rows, info = R.smoke_d1_rows(ICFG, 53_115)
    chunks = np.unique(rows // 32)
    assert info["n_chunks"] == 1660 and chunks.size == info["n_chunks_chosen"] == 83
    assert rows.size == info["n_rows"] and all(((rows // 32) == c).sum() in (32, 53_115 % 32) for c in chunks)
    assert np.array_equal(rows, R.smoke_d1_rows(ICFG, 53_115)[0])


# ======================================================================================================================
# The runner with a fake backend
# ======================================================================================================================


class FakeBackend(R.Backend):
    def __init__(self, ihash, fail=(), interrupt=(), fail_tests=()):
        super().__init__()
        self.ihash, self.fail, self.interrupt, self.fail_tests = ihash, set(fail), set(interrupt), set(fail_tests)
        self.calls: list = []

    def load(self, icfg, ipaths, needs_d0):
        self.calls.append(("load", needs_d0))

    def smoke_keep(self, icfg, base):
        return {"D1": np.arange(3)}, {"D1": {"n_rows": 3}}

    def train(self, configuration, run, seed, icfg, base, ipaths, out_dir, *, with_test, keep, check_limit,
              should_stop, show_progress):
        name = R.unit_name(configuration, run, seed)
        self.calls.append(("train", name, with_test, check_limit, keep is not None))
        out_dir.mkdir(parents=True, exist_ok=True)
        if name in self.fail:
            (out_dir / "failed.json").write_text("{}", encoding="utf-8")
            raise RuntimeError("boom")
        if name in self.interrupt:
            (out_dir / "interrupted.json").write_text("{}", encoding="utf-8")
            return {"status": "interrupted", "checks_completed": 1}
        done = {"improve_config_hash": self.ihash, "best_selection_score": 0.8, "seconds": 1.0,
                "train_rows_per_s": 1000.0, "checks_run": 3}
        if with_test:
            (out_dir / "preds_test.csv").write_text("id,prob\n", encoding="utf-8")
        (out_dir / "done.json").write_text(json.dumps(done), encoding="utf-8")
        return {"status": "done", **done}

    def add_tests(self, configuration, run, seed, icfg, base, ipaths, out_dir, *, keep, show_progress):
        name = R.unit_name(configuration, run, seed)
        self.calls.append(("add_tests", name))
        if name in self.fail_tests:
            raise RuntimeError("no tests")
        (out_dir / "preds_test.csv").write_text("id,prob\n", encoding="utf-8")
        return {"n_test": {"test": 5}, "from": "best.pt and norm.json", "seconds": 0.5}

    def load_models(self, run_dirs, icfg, base):
        self.calls.append(("models", tuple(d.name for d in run_dirs)))
        return [d.name for d in run_dirs]

    def inputs(self, base, sheets, reserved):
        self.calls.append(("inputs", tuple(sheets), reserved))
        return object()

    def score_sheet(self, base, inputs, sheet, models, out_dir, tag, allow_reserved, show_progress):
        self.calls.append(("score", sheet, tuple(models), out_dir.name, allow_reserved))
        return {"status": "done", "n_windows": 10, "channels_s": 1.0,
                "scorers": {k: {"windows_per_s_per_seed": 200.0} for k in models}}

    def release(self, models):
        pass


def make_runner(ipaths, plan, backend, cap_h=8.0, clock=None):
    t = [0.0]
    clk = clock or (lambda: t[0])
    dl = Deadline(start=0.0, cap_s=cap_h * 3600, reserve_s=15 * 60, clock=clk)
    opts = R.RunOptions(night=plan.night, smoke=plan.smoke, show_progress=False)
    return R.Runner(ICFG, SY.BASE, ipaths, opts, backend, plan, deadline=dl, clock=clk)


def night2_plan(ipaths, configs=("R0", "S1"), folds=(0, 1), seeds=(0, 1)):
    return R.NightPlan(night=2, smoke=False, configurations=configs, runs=tuple(f"outer_{k}" for k in folds),
                       seeds=seeds, with_test=True,
                       dev_sheets={f"outer_{k}": tuple(SPLITS["dev_sheets"][str(k)][:2]) for k in folds})


def test_runner_order_scoring_and_summary(ipaths):
    be = FakeBackend(improve_hash(ICFG), fail={"S1_outer_1_s1"})
    rn = make_runner(ipaths, night2_plan(ipaths), be)
    assert rn.run() == R.EXIT_OK
    trains = [c[1] for c in be.calls if c[0] == "train"]
    assert trains == ["R0_outer_0_s0", "R0_outer_0_s1", "S1_outer_0_s0", "S1_outer_0_s1",
                      "R0_outer_1_s0", "R0_outer_1_s1", "S1_outer_1_s0", "S1_outer_1_s1"]
    assert all(c[2] is True and c[3] is None and c[4] is False for c in be.calls if c[0] == "train")
    # fold 0's dev sheets are scored right after fold 0's units, by both configurations
    i_score0 = next(i for i, c in enumerate(be.calls) if c[0] == "score")
    assert be.calls[i_score0 - 1][0] == "inputs" and [c[1] for c in be.calls[:i_score0] if c[0] == "train"] == \
        trains[:4]
    scores = [c for c in be.calls if c[0] == "score"]
    assert scores[0] == ("score", "D0-a", ("R0", "S1"), "dev", False)
    assert scores[2] == ("score", "D1-a", ("R0",), "dev", False)  # S1 of fold 1 lost a seed: not scored
    s = json.loads((ipaths.results / "night2_summary.json").read_text(encoding="utf-8"))
    assert s["status"] == "finished" and s["missing_units"] == ["S1_outer_1_s1"]
    assert s["units"]["S1_outer_1_s1"]["status"] == R.FAILED and "boom" in s["units"]["S1_outer_1_s1"]["error"]
    assert s["scoring"]["dev"]["outer_1"]["not_ready"] == ["S1"] and any("S1" in m for m in s["missing_scores"])
    assert s["measurements"]["units"]["D0/resnet18"]["n"] == 4 and s["measurements"]["scoring"]["sheets"] == 4
    text = (ipaths.results / "night2_summary.json").read_text(encoding="utf-8")
    assert "utc" not in text.lower() and "2026-" not in text  # durations only, no timestamps
    assert ipaths.results == ipaths.base.root / "results" / "improve"

    # resume: finished units are skipped, the failed one is trained again
    be2 = FakeBackend(improve_hash(ICFG))
    make_runner(ipaths, night2_plan(ipaths), be2).run()
    assert [c[1] for c in be2.calls if c[0] == "train"] == ["S1_outer_1_s1"]
    s = json.loads((ipaths.results / "night2_summary.json").read_text(encoding="utf-8"))
    assert s["missing_units"] == [] and s["units"]["S1_outer_1_s1"]["previous_attempt"]["status"] == "failed"
    assert len(s["previous_invocations"]) == 1


def test_runner_never_overwrites_a_unit_of_another_config(ipaths):
    plan = night2_plan(ipaths, configs=("R0",), folds=(0,), seeds=(0,))
    d = ipaths.runs / "R0_outer_0_s0"
    d.mkdir(parents=True)
    (d / "done.json").write_text(json.dumps({"improve_config_hash": "0" * 64}), encoding="utf-8")
    be = FakeBackend(improve_hash(ICFG))
    make_runner(ipaths, plan, be).run()
    assert not [c for c in be.calls if c[0] == "train"]
    s = json.loads((ipaths.results / "night2_summary.json").read_text(encoding="utf-8"))
    assert s["missing_units"] == ["R0_outer_0_s0"] and "never overwritten" in s["units"]["R0_outer_0_s0"]["problem"]
    assert json.loads((d / "done.json").read_text(encoding="utf-8"))["improve_config_hash"] == "0" * 64


def test_night2_adds_test_predictions_to_night1_units(ipaths):
    n1 = R.NightPlan(night=1, smoke=False, configurations=("R0", "S1", "W1"), runs=("outer_0", "outer_1"), seeds=(0,),
                     with_test=False)
    make_runner(ipaths, n1, FakeBackend(improve_hash(ICFG))).run()
    assert not list(ipaths.runs.glob("*/preds_test.csv"))
    # a Night 2 whose seeds overlap Night 1's (shortlist R0, S1): the seed-0 units are Night 1's; one addition fails
    be = FakeBackend(improve_hash(ICFG), fail_tests={"S1_outer_1_s0"})
    make_runner(ipaths, night2_plan(ipaths), be).run()
    assert [c[1] for c in be.calls if c[0] == "add_tests"] == ["R0_outer_0_s0", "S1_outer_0_s0", "R0_outer_1_s0",
                                                                "S1_outer_1_s0"]
    assert [c[1] for c in be.calls if c[0] == "train"] == ["R0_outer_0_s1", "S1_outer_0_s1", "R0_outer_1_s1",
                                                            "S1_outer_1_s1"]
    s = json.loads((ipaths.results / "night2_summary.json").read_text(encoding="utf-8"))
    u = s["units"]["R0_outer_0_s0"]
    assert u["status"] == R.SKIPPED and u["n_test"] == {"test": 5} and "best.pt" in u["test_predictions"]["added_from"]
    assert s["missing_units"] == ["S1_outer_1_s0"] and "adding them failed" in s["units"]["S1_outer_1_s0"]["problem"]
    assert s["scoring"]["dev"]["outer_1"]["not_ready"] == ["S1"]  # a unit without its predictions is not finished
    # the next invocation adds the missing predictions only; units that have them are left alone
    be2 = FakeBackend(improve_hash(ICFG))
    make_runner(ipaths, night2_plan(ipaths), be2).run()
    assert [c[1] for c in be2.calls if c[0] in ("add_tests", "train")] == ["S1_outer_1_s0"]
    s = json.loads((ipaths.results / "night2_summary.json").read_text(encoding="utf-8"))
    assert s["missing_units"] == [] and not any("problem" in v for v in s["units"].values())
    # past the cap nothing is added; the unit counts as missing
    (ipaths.runs / "R0_outer_0_s0" / "preds_test.csv").unlink()
    t = [8 * 3600.0]
    be3 = FakeBackend(improve_hash(ICFG))
    make_runner(ipaths, night2_plan(ipaths), be3, clock=lambda: t[0]).run()
    s = json.loads((ipaths.results / "night2_summary.json").read_text(encoding="utf-8"))
    assert not [c for c in be3.calls if c[0] == "add_tests"] and "R0_outer_0_s0" in s["missing_units"]


def test_wall_clock_cap(ipaths):
    t = [0.0]
    be = FakeBackend(improve_hash(ICFG), interrupt={"R0_outer_0_s1"})
    orig = be.train

    def slow(*a, **k):
        t[0] += 3 * 3600  # each unit takes 3 h
        return orig(*a, **k)

    be.train = slow
    rn = make_runner(ipaths, night2_plan(ipaths), be, clock=lambda: t[0])
    rn.run()
    s = json.loads((ipaths.results / "night2_summary.json").read_text(encoding="utf-8"))
    st = {k: v["status"] for k, v in s["units"].items()}
    assert st["R0_outer_0_s0"] == R.DONE and st["R0_outer_0_s1"] == R.INTERRUPTED
    assert st["S1_outer_0_s0"] == R.DONE  # started at 6 h < 8 h - 15 min
    assert st["S1_outer_0_s1"] == R.NOT_STARTED and st["S1_outer_1_s1"] == R.NOT_STARTED
    assert s["status"] == "stopped_at_cap" and s["cap"]["reached"]
    assert all(v["status"] == R.NOT_STARTED for v in s["scoring"]["dev"].get("outer_0", {}).get("sheets", {}).values())


def test_night3_scores_the_reserved_sheets_only_in_full_mode(ipaths):
    full = R.NightPlan(night=3, smoke=False, configurations=("A1",), runs=("final",), seeds=(0, 1, 2),
                       with_test=False, reserved_sheets=("R-1", "R-2"))
    be = FakeBackend(improve_hash(ICFG))
    make_runner(ipaths, full, be).run()
    assert [c for c in be.calls if c[0] == "inputs"] == [("inputs", ("R-1", "R-2"), True)]
    assert [c for c in be.calls if c[0] == "score"] == [("score", "R-1", ("A1",), "final", True),
                                                        ("score", "R-2", ("A1",), "final", True)]
    smoke_ip = ImprovePaths(smoke=True, base=ipaths.base)
    s = R.night_plan(ICFG, 3, True, smoke_ip, SPLITS)
    be = FakeBackend(improve_hash(ICFG))
    make_runner(smoke_ip, s, be).run()
    assert [c for c in be.calls if c[0] == "score"] == [("score", "D0-a", ("S1",), "final", False)]
    assert all(c[3] == 2 and c[4] for c in be.calls if c[0] == "train")  # check limit and the smoke subset
    assert (smoke_ip.results / "night3_summary.json").exists() and smoke_ip.base.root / "data" in \
        smoke_ip.results.parents


def test_main_exit_codes(tmp_path, monkeypatch):
    monkeypatch.delenv("LANDSLIDE_DATA_DIR", raising=False)
    ip = ImprovePaths(smoke=True, base=Paths(root=tmp_path))
    plan = R.night_plan(ICFG, 1, True, ip, SPLITS)

    def ok_pf(*a, **k):
        return PF.PreflightReport(checks=[PF.Check("x", True, "fine")], seconds=0.1), plan

    def bad_pf(*a, **k):
        return PF.PreflightReport(checks=[PF.Check("x", False, "broken")], seconds=0.1), None

    args = ["--night", "1", "--smoke", "--root", str(tmp_path), "--no-progress"]
    assert R.main(args, preflight=bad_pf, icfg=ICFG, base=SY.BASE) == R.EXIT_PREFLIGHT
    assert R.main(args + ["--dry-run"], preflight=ok_pf, icfg=ICFG, base=SY.BASE) == R.EXIT_OK
    assert not (ip.results / "night1_summary.json").exists()
    be = FakeBackend(improve_hash(ICFG))
    assert R.main(args, preflight=ok_pf, backend=be, icfg=ICFG, base=SY.BASE) == R.EXIT_OK
    assert len([c for c in be.calls if c[0] == "train"]) == 9
    assert (ip.results / "night1_summary.json").exists() and not (tmp_path / "results").exists()
    assert list((tmp_path / "data" / "improve" / "smoke" / "logs").glob("night1_*.log"))
    s = json.loads((ip.results / "night1_summary.json").read_text(encoding="utf-8"))
    assert s["log_dir"] == "data/improve/smoke/logs" and "log_file" not in s  # the log's name holds the start time
    assert not re.search(r"20\d{6}_\d{6}", json.dumps(s))


# ======================================================================================================================
# End to end on synthetic data, with the real backend
# ======================================================================================================================


def test_real_backend_on_synthetic_data(tmp_path, monkeypatch):
    monkeypatch.delenv("LANDSLIDE_DATA_DIR", raising=False)
    (tmp_path / "world").mkdir()
    splits, d1, d0 = SY.protocol_world(tmp_path / "world")
    wd = tmp_path / "w"
    wd.mkdir()
    weights = {"resnet18": SY.fake_weights(wd / "r18.pth")}
    icfg, base = SY.improve_cfg(), SY.base_cfg()
    ip = ImprovePaths(base=Paths(root=tmp_path))
    plan = R.NightPlan(night=1, smoke=False, configurations=("R0", "S1"), runs=("outer_0",), seeds=(0,),
                       with_test=False, check_limit=1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    be = R.Backend(device=dev, weights=weights, splits=splits, d0=d0, d1=d1, base_paths=ip.base)
    dl = Deadline(start=0.0, cap_s=8 * 3600, reserve_s=900, clock=lambda: 0.0)
    rn = R.Runner(icfg, base, ip, R.RunOptions(night=1, show_progress=False), be, plan, deadline=dl,
                  clock=lambda: 0.0)
    assert rn.run() == R.EXIT_OK
    s = json.loads((ip.results / "night1_summary.json").read_text(encoding="utf-8"))
    assert s["missing_units"] == [] and set(s["units"]) == {"R0_outer_0_s0", "S1_outer_0_s0"}
    for name, u in s["units"].items():
        assert u["status"] == R.DONE and u["checks_run"] == 1 and 0 <= u["best_selection_score"] <= 1
        assert (ip.runs / name / "best.pt").exists() and not (ip.runs / name / "preds_test.csv").exists()
    assert list((ip.out_root / "norm").glob("D1_*.json"))  # S1's normalisation cached for the run
    models = be.load_models([ip.runs / "S1_outer_0_s0"], icfg, base)
    assert models[0].seed == 0 and not models[0].model.training
    bad = copy.deepcopy(icfg)
    bad["runner"]["wall_clock_h"] = 7.0  # another improve config hash
    with pytest.raises(ValueError, match="trained under improve config"):
        be.load_models([ip.runs / "S1_outer_0_s0"], bad, base)

    # Night 2 on the same runs: seed 0 is Night 1's (outer-test predictions added from the kept weights), seed 1
    # trains with them
    plan2 = R.NightPlan(night=2, smoke=False, configurations=("R0", "S1"), runs=("outer_0",), seeds=(0, 1),
                        with_test=True, check_limit=1)
    rn2 = R.Runner(icfg, base, ip, R.RunOptions(night=2, show_progress=False), be, plan2, deadline=dl,
                   clock=lambda: 0.0)
    assert rn2.run() == R.EXIT_OK
    s = json.loads((ip.results / "night2_summary.json").read_text(encoding="utf-8"))
    assert s["missing_units"] == [] and len(s["units"]) == 4
    assert [s["units"][f"{c}_outer_0_s0"]["status"] for c in ("R0", "S1")] == [R.SKIPPED, R.SKIPPED]
    from landslide.improve.units import protocol_rows

    n_test = {"test": len(protocol_rows(d1[1], splits, "outer_0")[2])}
    assert n_test["test"] > 0
    assert s["units"]["S1_outer_0_s0"]["n_test"] == s["units"]["S1_outer_0_s1"]["n_test"] == n_test
    assert all((ip.runs / name / "preds_test.csv").exists() for name in s["units"])
    assert (ip.runs / "R0_outer_0_s0" / "tests_added.json").exists()
