"""Tests for `landslide.improve.preflight` in a temporary git repository with synthetic files: the commit gates
(fatal in full mode, warnings in smoke mode), the GI-1 record, Night 2's and Night 3's committed files, the dataset
and weight checks, and the whole preflight with injected machine probes."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from landslide import preflight as PF
from landslide.config import load_config
from landslide.improve import preflight as IP
from landslide.improve.config import improve_hash, load_improve_config, splits_hash
from landslide.improve.paths import ImprovePaths
from landslide.paths import REPO_ROOT, Paths

BASE = load_config()
GPU_OK = PF.GpuInfo(available=True, name="fake GPU", free_bytes=11 * PF.GIB, total_bytes=12 * PF.GIB)


def git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def commit_all(root, msg="c"):
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", msg)


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    """A git repository with the real configs, a passing GI-1 record, synthetic D1 (3 rows), splits and weights."""
    monkeypatch.delenv("LANDSLIDE_DATA_DIR", raising=False)
    root = tmp_path
    git(root, "init", "-q")
    git(root, "config", "user.email", "t@example.com")
    git(root, "config", "user.name", "t")
    (root / "configs").mkdir()
    shutil.copy(REPO_ROOT / "configs" / "landslide.json", root / "configs")
    shutil.copy(REPO_ROOT / "configs" / "landslide.sha256", root / "configs")
    icfg = load_improve_config()
    ip = ImprovePaths(base=Paths(root=root))
    # weights: the real ResNet-18 file (its entry must equal the replication config's), linked, not copied; a
    # stand-in ResNet-34 file with its hash in the config
    ck = ip.base.torch_home / "hub" / "checkpoints"
    ck.mkdir(parents=True)
    real18 = Paths().torch_home / "hub" / "checkpoints" / icfg["weights"]["resnet18"]["file"]
    if not real18.is_file():
        pytest.skip("the cached ResNet-18 weights are not available")
    try:
        os.link(real18, ck / real18.name)
    except OSError:
        shutil.copy(real18, ck / real18.name)
    data = b"resnet34" * 1000
    (ck / icfg["weights"]["resnet34"]["file"]).write_bytes(data)
    icfg["weights"]["resnet34"]["sha256"] = hashlib.sha256(data).hexdigest()
    (root / "configs" / "improve.json").write_text(json.dumps(icfg, indent=2), encoding="utf-8")
    (root / "results" / "improve").mkdir(parents=True)
    (root / "results" / "improve" / "regression_r0.json").write_text(json.dumps({"pass": True}), encoding="utf-8")
    # splits and D1
    ip.d1.mkdir(parents=True)
    (ip.data / "splits.json").write_text(json.dumps({"splits_hash": splits_hash(icfg),
                                                     "dev_sheets": {str(k): [f"D{k}"] for k in range(5)},
                                                     "reserved": {"flysch": ["R1"], "nonflysch": []}}),
                                         encoding="utf-8")
    px = int(icfg["datasets"]["D1"]["stored_px"])
    np.save(ip.d1 / "patches.npy", np.zeros((3, 7, px, px), dtype=np.float16))
    pd.DataFrame({"id": [0, 1, 2], "label": [1, 0, 0], "source": ["positive", "random", "background"],
                  "stratum": "F_ZLMS", "sheet": "x", "block": "b", "pair_id": [0, 0, -1]}).to_csv(ip.d1 / "meta.csv",
                                                                                                   index=False)
    (ip.d1 / "build_info.json").write_text(json.dumps({
        "patches": {"shape": [3, 7, px, px], "bytes": (ip.d1 / "patches.npy").stat().st_size},
        "splits_hash": splits_hash(icfg)}), encoding="utf-8")
    (root / ".gitignore").write_text("data/\n", encoding="utf-8")
    commit_all(root, "setup")
    return root, icfg, ip


def freeze(root, icfg):
    (root / "configs" / "improve.sha256").write_text(improve_hash(icfg) + "\n", encoding="utf-8")


def run(icfg, ip, night=1, smoke=False):
    disk = lambda p: SimpleNamespace(free=50 * PF.GIB)  # noqa: E731
    return IP.run_preflight(icfg, BASE, ip, night, smoke, gpu_probe=lambda: GPU_OK, disk_usage=disk)


def names(report, fatal=True):
    return {c.name for c in (report.problems if fatal else report.warnings)}


def test_commit_problem(repo):
    root, _, _ = repo
    p = root / "results" / "improve" / "regression_r0.json"
    assert IP.commit_problem(root, p) is None
    p.write_text(json.dumps({"pass": True, "x": 1}), encoding="utf-8")
    assert "uncommitted" in IP.commit_problem(root, p)
    new = root / "results" / "improve" / "other.json"
    new.write_text("{}", encoding="utf-8")
    assert "not committed" in IP.commit_problem(root, new)


def test_freeze_gate_fatal_in_full_mode_warning_in_smoke(repo):
    root, icfg, ip = repo
    rep, plan = run(icfg, ip)
    assert names(rep) == {"freeze", "d0"}, rep.message()  # not frozen; D0 (R0's dataset) is absent here
    rep, _ = run(icfg, ip, smoke=True)
    assert "freeze" not in names(rep) and "freeze" in names(rep, fatal=False)
    freeze(root, icfg)
    rep, _ = run(icfg, ip)
    assert "freeze" in names(rep)  # written but not committed
    commit_all(root, "freeze")
    rep, plan = run(icfg, ip)
    assert "freeze" not in names(rep) and rep.info["freeze_commit"]
    assert plan.night == 1 and len(plan.units()) == 18
    other = copy.deepcopy(icfg)
    other["runner"]["wall_clock_h"] = 7.0
    rep, _ = run(other, ip)
    assert any("differs" in c.detail for c in rep.problems if c.name == "freeze")


def test_regression_record_is_required(repo):
    root, icfg, ip = repo
    p = root / "results" / "improve" / "regression_r0.json"
    p.write_text(json.dumps({"pass": False}), encoding="utf-8")
    assert "regression" in names(run(icfg, ip, smoke=True)[0])
    p.unlink()
    assert "regression" in names(run(icfg, ip, smoke=True)[0])


def test_night2_and_night3_gate_files(repo):
    root, icfg, ip = repo
    freeze(root, icfg)
    commit_all(root, "freeze")
    rep, plan = run(icfg, ip, night=2)
    assert "plan" in names(rep) and plan is None
    sl = root / icfg["paths"]["shortlist"]
    sl.write_text(json.dumps({"shortlist": ["R0", "S1", "W1", "A1"]}), encoding="utf-8")
    rep, plan = run(icfg, ip, night=2)
    assert any("not committed" in c.detail for c in rep.problems if c.name == "plan")
    commit_all(root, "shortlist")
    rep, plan = run(icfg, ip, night=2)
    assert "plan" not in names(rep) and plan.configurations == ("R0", "S1", "W1", "A1")
    (root / icfg["paths"]["selection"]).write_text(json.dumps({"chosen": "W1"}), encoding="utf-8")
    pre = root / icfg["paths"]["final_preregistration"]
    pre.parent.mkdir(parents=True, exist_ok=True)
    pre.write_text("# the final check\n", encoding="utf-8")
    rep, plan = run(icfg, ip, night=3)
    assert sum("not committed" in c.detail for c in rep.problems if c.name == "plan") == 2
    commit_all(root, "selection and pre-registration")
    rep, plan = run(icfg, ip, night=3)
    assert "plan" not in names(rep) and plan.configurations == ("W1",)


def test_dataset_and_weight_problems_are_reported(repo):
    root, icfg, ip = repo
    meta = pd.read_csv(ip.d1 / "meta.csv")
    meta.iloc[:2].to_csv(ip.d1 / "meta.csv", index=False)
    bad = copy.deepcopy(icfg)
    bad["weights"]["resnet34"]["sha256"] = "0" * 64
    rep, _ = run(bad, ip, smoke=True)
    d1 = [c.detail for c in rep.problems if c.name == "d1"]
    assert any("3 patches" in d and "2 rows" in d for d in d1)
    assert [c.detail for c in rep.problems if c.name == "weights"][0].startswith("data/cache/torch")
    assert {c.name for c in rep.checks if c.ok and c.name == "weights"}  # resnet18 still passes


def test_gpu_and_disk(repo):
    root, icfg, ip = repo
    low = PF.GpuInfo(available=True, name="fake GPU", free_bytes=2 * PF.GIB, total_bytes=12 * PF.GIB)
    rep, _ = IP.run_preflight(icfg, BASE, ip, 1, True, gpu_probe=lambda: low,
                              disk_usage=lambda p: SimpleNamespace(free=1 * PF.GIB))
    assert {"gpu", "disk"} <= names(rep)
