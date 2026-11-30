"""Tests for `configs/improve.json` and `landslide.improve.config`: the base is the frozen replication config, R0
equals the replication recipe, the configurations resolve to the plan's list (PLAN_IMPROVEMENT.md §5, I-00), and the
hashes and streams behave."""

import copy

import pytest

from landslide.config import config_hash, frozen_hash, load_config
from landslide.improve.config import (changed_groups, configuration_names, improve_hash, load_improve_config,
                                      n_changes, recipe_r0, resolve, splits_hash, splits_rng)

CFG = load_improve_config()
BASE = load_config()


def test_base_is_the_frozen_replication_config():
    assert CFG["base"]["config_hash"] == config_hash(BASE) == frozen_hash()


def test_r0_is_the_replication_recipe():
    r0, tr = recipe_r0(CFG), BASE["train"]
    assert r0["arch"] == BASE["model"]["arch"]
    assert r0["lr"] == tr["lr"] and r0["weight_decay"] == tr["weight_decay"]
    assert r0["batch_size"] == tr["batch_size"] and r0["max_epochs"] == tr["max_epochs"]
    assert r0["warmup_epochs"] == tr["warmup_epochs"]
    assert r0["patience_checks"] == tr["early_stopping"]["patience"] and r0["check_every_epochs"] == 1
    assert (r0["head_dropout"], r0["translate_px"], r0["noise_std"], r0["sampling"]) == (0.0, 0, 0.0, "uniform")
    assert r0["dataset"] == "D0" and r0["training_rows"] == "matched_and_background"


def test_configurations_are_the_plan_list():
    assert configuration_names(CFG) == ["R0", "D1", "S1", "S2", "W1", "A1", "A2", "B1", "P1"]
    assert {c: n_changes(CFG, c) for c in configuration_names(CFG)} == {
        "R0": 0, "D1": 1, "S1": 2, "S2": 3, "W1": 3, "A1": 3, "A2": 4, "B1": 3, "P1": 3}
    s1 = resolve(CFG, "S1")
    assert (s1["dataset"], s1["max_epochs"], s1["warmup_epochs"], s1["check_every_epochs"],
            s1["patience_checks"]) == ("D1", 12, 0.5, 0.25, 8)
    assert resolve(CFG, "S2") == {**s1, "lr": 0.0001}
    assert resolve(CFG, "W1") == {**s1, "weight_decay": 0.05, "head_dropout": 0.3}
    assert resolve(CFG, "A1") == {**s1, "translate_px": 8, "noise_std": 0.05}
    assert resolve(CFG, "A2") == {**resolve(CFG, "W1"), "translate_px": 8, "noise_std": 0.05}
    assert resolve(CFG, "B1") == {**s1, "arch": "resnet34"}   # I-00: B1 = S1 on ResNet-34
    assert resolve(CFG, "P1") == {**s1, "sampling": "stratum_sqrt"}
    assert changed_groups(CFG, "A2") == ["dataset", "schedule", "regularisation", "augmentation"]


def test_configuration_list_is_well_formed():
    names = configuration_names(CFG)
    assert len(set(names)) == len(names) and names[0] == "R0" and CFG["configurations"][0]["base"] is None
    for i, c in enumerate(CFG["configurations"][1:], start=1):
        assert c["base"] in names[:i], f"{c['name']}: its base must come earlier in the list"
    r0 = recipe_r0(CFG)
    grouped = [k for keys in CFG["change_groups"].values() for k in keys]
    assert len(grouped) == len(set(grouped)) and set(grouped) <= set(r0)
    overridden = {k for c in CFG["configurations"] for k in c["overrides"]}
    assert overridden <= set(grouped), "every overridden key must belong to a change group"
    assert set(r0) <= set(CFG["recipe_keys"]), "every recipe key must be defined in recipe_keys"


def test_resolve_rejects_bad_configurations():
    bad = copy.deepcopy(CFG)
    bad["configurations"].append({"name": "X", "base": "S1", "overrides": {"momentum": 0.9}, "why": ""})
    with pytest.raises(KeyError, match="unknown keys"):
        resolve(bad, "X")
    bad["configurations"][-1] = {"name": "X", "base": "Y", "overrides": {}, "why": ""}
    with pytest.raises(KeyError, match="unknown base"):
        resolve(bad, "X")
    with pytest.raises(KeyError):
        resolve(CFG, "nope")


def test_translation_fits_the_stored_patch():
    t = max(resolve(CFG, c)["translate_px"] for c in configuration_names(CFG))
    assert BASE["patch"]["px"] + 2 * t <= CFG["datasets"]["D1"]["stored_px"]
    assert (CFG["datasets"]["D1"]["stored_px"] - BASE["patch"]["px"]) % 2 == 0   # a centred crop exists


def test_hashes():
    other = copy.deepcopy(CFG)
    other["status"] = "FROZEN"
    assert improve_hash(other) == improve_hash(CFG)
    other["runner"]["wall_clock_h"] = 9.0
    assert improve_hash(other) != improve_hash(CFG) and splits_hash(other) == splits_hash(CFG)
    other["splits"]["seed"] += 1
    assert splits_hash(other) != splits_hash(CFG)


def test_streams_and_indices_are_distinct():
    sp = CFG["splits"]
    assert len(set(sp["streams"].values())) == len(sp["streams"])
    assert len(set(sp["inner_val"]["runs"].values())) == len(sp["inner_val"]["runs"])
    n = sp["outer_folds"]["n"]
    assert set(sp["inner_val"]["runs"]) == {f"outer_{k}" for k in range(n)} | {"final"}
    a = splits_rng(CFG, "outer_folds", 0).integers(0, 2**31, 4)
    assert (a == splits_rng(CFG, "outer_folds", 0).integers(0, 2**31, 4)).all()
    assert (a != splits_rng(CFG, "outer_folds", 1).integers(0, 2**31, 4)).any()
    with pytest.raises(KeyError):
        splits_rng(CFG, "unregistered")


def test_nights_and_selection_values():
    n = CFG["splits"]["outer_folds"]["n"]
    nights = CFG["nights"]
    assert nights["1"]["outer_folds"] == [0, 1] and CFG["seeds"][nights["1"]["seeds"]] == [0]
    assert nights["2"]["outer_folds"] == list(range(n)) and CFG["seeds"][nights["2"]["seeds"]] == [1, 2]
    assert not set(CFG["seeds"]["screening"]) & set(CFG["seeds"]["confirmation"])  # Night 2 re-tests from scratch
    assert CFG["seeds"][nights["3"]["seeds"]] == BASE["train"]["seeds"]
    assert all(CFG["smoke"]["seeds"][k] == CFG["seeds"][v["seeds"]] for k, v in nights.items())  # smoke = night
    sel = CFG["selection"]
    assert sel["guard"]["reference"] == "R0" and sel["guard"]["tolerance"] == sel["tie_margin"] == 0.005
    assert sel["shortlist_size"] == 3
    assert CFG["runner"]["wall_clock_h"] == 8.0


def test_weights_block():
    w = CFG["weights"]
    assert w["resnet18"] == {k: BASE["sources"]["weights"][k] for k in ("file", "sha256")}
    import torchvision
    from pathlib import Path
    from urllib.parse import urlparse
    for arch in ("resnet18", "resnet34"):
        url = torchvision.models.get_model_weights(arch)["IMAGENET1K_V1"].url
        assert w[arch]["file"] == Path(urlparse(url).path).name
        assert len(w[arch]["sha256"]) == 64 and w[arch]["sha256"].startswith(w[arch]["file"].split("-")[1][:8])
    assert {resolve(CFG, c)["arch"] for c in configuration_names(CFG)} <= set(w) - {"note"}


def test_training_streams_and_regression_block():
    st = CFG["training"]["streams"]
    assert set(st) == {"order", "d4", "shift", "noise"} and len(set(st.values())) == 4
    reg = CFG["regression"]
    assert (reg["run"], reg["seed"], reg["reference_dir"]) == ("a_f0", 0, "data/runs/a_f0_s0")
