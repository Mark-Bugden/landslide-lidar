"""Synthetic data for the improvement trainer's tests (no real patch is read).

- `replication_world`: a D0-like table, splits in the replication's format (folds_a, group_b, inner_val) and float16
  patches at PX, for `landslide.train.train_unit` and `units.replication_unit`;
- `protocol_world`: blocks with outer folds, splits in the improvement format (blocks, inner_val, reserved,
  stage1_sheets), a D1-like table with stored patches of STORED px (saved to a .npy file) and a D0-like table at PX.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision

from landslide.config import load_config
from landslide.improve.config import load_improve_config

BASE = load_config()
ICFG = load_improve_config()
PX, STORED = 32, 48
N_CH = len(BASE["channels"])
SOURCES = ("random", "quarry", "cut")


def base_cfg() -> dict:
    c = copy.deepcopy(BASE)
    c["patch"]["px"] = PX
    return c


def improve_cfg() -> dict:
    return copy.deepcopy(ICFG)


def fake_weights(path: Path, arch: str = "resnet18") -> Path:
    """Random-init ImageNet-shaped weights (the trainer loads them like the real file)."""
    torch.manual_seed(1234)
    torch.save(torchvision.models.get_model(arch, weights=None).state_dict(), path)
    return path


def patches(meta: pd.DataFrame, px: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(len(meta), N_CH, px, px)) * 3 + 10
    x[meta["label"].to_numpy() == 1, 0] += 0.4  # a weak signal, so the AUCs are not all 0.5
    return x.astype(np.float16)


# ---------------------------------------------------------------------------------------------------------------
# Replication format
# ---------------------------------------------------------------------------------------------------------------

REP_BLOCKS = [(f"F{i}", i % 5, "train" if i < 6 else "test") for i in range(10)] + \
             [(f"N{i}", -1, "train" if i < 2 else "test") for i in range(4)]
REP_INNER = {"a_f0": ["F1"], "a_f1": ["F2"], "a_f2": ["F3"], "a_f3": ["F4"], "a_f4": ["F0"], "b": ["F2", "N1"],
             "s2": ["F7", "N3"]}


def replication_world(n_per_block: int = 64, n_bg: int = 4, seed: int = 0):
    rows = []
    for b, fold, g in REP_BLOCKS:
        stratum = "F_ZLMS" if fold >= 0 else "N_other"
        for j in range(n_per_block):
            pos = j % 2 == 1
            rows.append({"label": int(pos), "source": "positive" if pos else SOURCES[j // 2 % 3], "fold": fold,
                         "group_b": g, "block": b, "sheet": f"{b}-{j % 3}", "stratum": stratum})
        for _ in range(n_bg):
            rows.append({"label": 0, "source": "background", "fold": fold, "group_b": g, "block": b,
                         "sheet": f"{b}-0", "stratum": stratum})
    meta = pd.DataFrame(rows)
    meta.insert(0, "id", np.arange(len(meta)) + 1000)
    splits = {
        "stage2": {"flysch": [], "nonflysch": []},
        "folds_a": {str(k): {"blocks": [b for b, f, _ in REP_BLOCKS if f == k], "sheets": [], "n_eligible": 0}
                    for k in range(5)},
        "group_b": {"train_blocks": [b for b, _, g in REP_BLOCKS if g == "train"],
                    "test_blocks": [b for b, _, g in REP_BLOCKS if g == "test"]},
        "inner_val": REP_INNER,
        "config_hash": "synthetic",
    }
    return meta, splits, patches(meta, PX, seed)


# ---------------------------------------------------------------------------------------------------------------
# Improvement format
# ---------------------------------------------------------------------------------------------------------------

# block, stratum, outer fold
PROT_BLOCKS = [(f"Z{i}", "F_ZLMS", i % 5) for i in range(10)] + [(f"O{i}", "N_other", i % 5) for i in range(10)] + \
              [("S0", "N_ZLMS", 0), ("S1", "N_ZLMS", 1), ("S2", "N_ZLMS", 2)]
PROT_INNER = {"outer_0": ["Z1", "O1"], "outer_1": ["Z2", "O2"], "final": ["Z3", "O3"]}
RESERVED = {"flysch": ["R-1"], "nonflysch": ["R-2"]}


def protocol_splits() -> dict:
    blocks = {b: {"stratum": s, "outer_fold": f, "n_eligible": 10, "sheets": [f"{b}-{j}" for j in range(3)]}
              for b, s, f in PROT_BLOCKS}
    return {"reserved": RESERVED, "stage1_sheets": sorted(s for v in blocks.values() for s in v["sheets"]),
            "outer_folds": {str(k): {"blocks": sorted(b for b, _, f in PROT_BLOCKS if f == k)} for k in range(5)},
            "inner_val": PROT_INNER, "dev_sheets": {}, "blocks": blocks}


def protocol_meta(n_pairs: int, n_bg: int, start_id: int = 0) -> pd.DataFrame:
    rows = []
    for b, s, _ in PROT_BLOCKS:
        k = n_pairs // 3 if s == "N_ZLMS" else n_pairs
        for j in range(k):
            for lab in (1, 0):
                rows.append({"label": lab, "source": "positive" if lab else SOURCES[j % 3], "block": b,
                             "sheet": f"{b}-{j % 3}", "stratum": s, "pair_id": len(rows) // 2})
        for j in range(n_bg):
            rows.append({"label": 0, "source": "background", "block": b, "sheet": f"{b}-{j % 3}", "stratum": s,
                         "pair_id": -1})
    meta = pd.DataFrame(rows)
    meta.insert(0, "id", np.arange(len(meta)) + start_id)
    return meta


def protocol_world(tmp: Path, n_pairs: int = 12, n_bg: int = 8, seed: int = 0):
    """(splits, (d1 path, d1 meta), (d0 array, d0 meta)). D1's id is its row number, as in the real D1."""
    d1_meta = protocol_meta(n_pairs, n_bg)
    path = Path(tmp) / "d1_patches.npy"
    np.save(path, patches(d1_meta, STORED, seed))
    d0_meta = protocol_meta(max(n_pairs // 2, 3), n_bg // 2, start_id=10_000)
    return protocol_splits(), (path, d1_meta), (patches(d0_meta, PX, seed + 1), d0_meta)
