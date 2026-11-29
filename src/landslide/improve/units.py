"""What one training unit trains on, stops early on and predicts (task I-03; `docs/IMPROVEMENT_PROTOCOL.md`).

A unit is a configuration x run x seed. Its rows:

- **training rows**: the recipe's dataset (D0 or D1), every sample type (positives, slope-matched negatives and
  background; `training_rows` = matched_and_background), in the run's training blocks minus its inner-val blocks;
- **evaluation rows** (early stopping, inner metrics): D1's rows in the run's inner-val blocks, for every
  configuration (I01-4); a model sees their 150 px centre crops;
- **test rows**: D1's rows in the outer-test fold (run `outer_<k>` only). Their predictions are written, never scored
  here (GI-3).

Run `outer_<k>` trains on every outer fold but k; run `final` on every stage-1 block. Every row must lie on a
stage-1 sheet: a row on one of the 20 reserved sheets raises, so the CNN never sees a reserved-sheet window in
training or selection (rule 2).

`replication_unit` builds the regression unit of I-03 instead: the replication's own rows of a run (its splits, its
inner validation on D0), which R0's recipe must reproduce bit for bit.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from landslide.improve.config import resolve
from landslide.improve.paths import ImprovePaths
from landslide.paths import Paths
from landslide.train import select_unit_rows

POSITIVE, MATCHED, BACKGROUND = "positive", "matched", "background"
META_COLUMNS = ("id", "label", "source", "stratum", "sheet", "block")


def sample_kind(meta: pd.DataFrame) -> np.ndarray:
    """positive (label 1), background (source background) or matched (a slope-matched negative) per row."""
    label = meta["label"].to_numpy()
    src = meta["source"].astype(str).to_numpy()
    kind = np.where(label == 1, POSITIVE, np.where(src == BACKGROUND, BACKGROUND, MATCHED))
    if ((label == 1) & (src != POSITIVE)).any() or ((label == 0) & (src == POSITIVE)).any():
        raise ValueError("meta: label and source disagree")
    return kind


@dataclass(frozen=True)
class PatchSet:
    """Rows of one stored dataset. `data` is the (N, C, S, S) float16 array or its .npy path; `meta` its table
    (row i describes data[i]); `rows` positional indices into both, in the unit's order."""

    name: str
    data: np.ndarray | Path
    meta: pd.DataFrame
    rows: np.ndarray

    def __post_init__(self) -> None:
        missing = [c for c in META_COLUMNS if c not in self.meta.columns]
        if missing:
            raise KeyError(f"{self.name}: meta lacks columns {missing}")

    @property
    def stored_px(self) -> int:
        arr = np.load(self.data, mmap_mode="r") if isinstance(self.data, Path) else self.data
        return int(arr.shape[-1])

    @property
    def ids(self) -> np.ndarray:
        return self.meta["id"].to_numpy()[self.rows]

    @property
    def labels(self) -> np.ndarray:
        return self.meta["label"].to_numpy().astype(np.float32)[self.rows]

    @property
    def kinds(self) -> np.ndarray:
        return sample_kind(self.meta)[self.rows]

    def __len__(self) -> int:
        return len(self.rows)


@dataclass(frozen=True)
class UnitSpec:
    """Everything a unit needs besides the configs: its recipe and its rows."""

    unit: str
    configuration: str
    run: str
    seed: int
    recipe: dict[str, Any]
    train: PatchSet
    val: PatchSet
    tests: dict[str, PatchSet] = field(default_factory=dict)
    protocol: str = "improve"


# ======================================================================================================================
# Protocol rows
# ======================================================================================================================


def block_folds(splits: Mapping[str, Any]) -> dict[str, int]:
    return {b: int(v["outer_fold"]) for b, v in splits["blocks"].items()}


def protocol_rows(meta: pd.DataFrame, splits: Mapping[str, Any], run: str) -> tuple[np.ndarray, np.ndarray,
                                                                                    np.ndarray]:
    """(training, inner-val, outer-test) positional rows of `meta` for a run, each ascending. Raises if a row lies on
    a reserved sheet or outside the stage-1 blocks."""
    check_outside_reserved(meta, splits)
    folds = block_folds(splits)
    block = meta["block"].astype(str)
    unknown = sorted(set(block) - set(folds))
    if unknown:
        raise ValueError(f"rows in blocks that are not stage-1 blocks of the splits: {unknown[:5]}")
    if run not in splits["inner_val"]:
        raise KeyError(f"splits.inner_val has no run {run!r}")
    fold = block.map(folds).to_numpy()
    inner = block.isin(set(splits["inner_val"][run])).to_numpy()
    if run == "final":
        test = np.zeros(len(meta), dtype=bool)
    elif run.startswith("outer_"):
        test = fold == int(run.removeprefix("outer_"))
    else:
        raise ValueError(f"unknown run {run!r} (outer_<k> or final)")
    if (inner & test).any():
        raise ValueError(f"{run}: an inner-val block lies in the outer-test fold")
    train = ~inner & ~test
    return np.flatnonzero(train), np.flatnonzero(inner), np.flatnonzero(test)


def check_outside_reserved(meta: pd.DataFrame, splits: Mapping[str, Any]) -> None:
    """Every row must lie on a stage-1 sheet of the splits; a row on a reserved sheet raises."""
    reserved = set(splits["reserved"]["flysch"]) | set(splits["reserved"]["nonflysch"])
    sheets = set(meta["sheet"].astype(str))
    on_reserved = sorted(sheets & reserved)
    if on_reserved:
        raise ValueError(f"rows on reserved sheets {on_reserved[:5]}: the reserved sheets stay untouched")
    stray = sorted(sheets - set(splits["stage1_sheets"]))
    if stray:
        raise ValueError(f"rows on sheets that are not stage-1 sheets: {stray[:5]}")


def _subset(rows: np.ndarray, keep: np.ndarray | None) -> np.ndarray:
    if keep is None:
        return rows
    return rows[np.isin(rows, np.asarray(keep, dtype=np.int64))]


def protocol_unit(configuration: str, run: str, seed: int, icfg: Mapping[str, Any], *,
                  ipaths: ImprovePaths | None = None, splits: Mapping[str, Any] | None = None,
                  d0: tuple[np.ndarray | Path, pd.DataFrame] | None = None,
                  d1: tuple[np.ndarray | Path, pd.DataFrame] | None = None,
                  with_test: bool = False, keep: Mapping[str, np.ndarray] | None = None) -> UnitSpec:
    """The unit `configuration` x `run` x `seed` of the protocol.

    Data default to the real files (D0 under `data/dataset/`, D1 under `data/improve/D1/`, the splits in
    `data/improve/splits.json`); pass (array or path, meta) pairs to use others. `keep` ({"D0": rows, "D1": rows})
    restricts a dataset's rows (the smoke subset). `with_test` adds the outer-test rows (Night 2).
    """
    ipaths = ipaths or ImprovePaths()
    recipe = resolve(dict(icfg), configuration)
    if recipe["training_rows"] != "matched_and_background":
        raise ValueError(f"training_rows {recipe['training_rows']!r} is not implemented")
    if splits is None:
        splits = json.loads(ipaths.splits_json.read_text(encoding="utf-8"))
    if d1 is None:
        d1 = (ipaths.d1 / "patches.npy", pd.read_csv(ipaths.d1 / "meta.csv"))
    keep = keep or {}
    sets = {"D1": d1}
    if recipe["dataset"] == "D0":
        if d0 is None:
            p = ipaths.base
            d0 = (p.patches_npy, pd.read_csv(p.meta_csv))
        sets["D0"] = d0
    elif recipe["dataset"] != "D1":
        raise ValueError(f"unknown dataset {recipe['dataset']!r}")
    rows = {name: protocol_rows(m, splits, run) for name, (_, m) in sets.items()}
    data = {name: Path(a) if isinstance(a, (str, Path)) else a for name, (a, _) in sets.items()}

    ds = recipe["dataset"]
    train = PatchSet(ds, data[ds], sets[ds][1], _subset(rows[ds][0], keep.get(ds)))
    val = PatchSet("D1", data["D1"], d1[1], _subset(rows["D1"][1], keep.get("D1")))
    tests = {}
    if with_test and run != "final":
        tests["test"] = PatchSet("D1", data["D1"], d1[1], _subset(rows["D1"][2], keep.get("D1")))
    for name, ps in [("training", train), ("inner-val", val)]:
        if len(np.unique(ps.labels)) < 2:
            raise ValueError(f"{configuration}_{run}: the {name} rows ({len(ps)}) do not contain both classes")
    return UnitSpec(f"{configuration}_{run}_s{seed}", configuration, run, int(seed), recipe, train, val, tests)


def replication_unit(run: str, seed: int, icfg: Mapping[str, Any], *, paths: Paths | None = None,
                     data: np.ndarray | Path | None = None, meta: pd.DataFrame | None = None,
                     splits: Mapping[str, Any] | None = None) -> UnitSpec:
    """The replication's unit `run` x `seed` (e.g. a_f0, 0) with R0's recipe: D0, the replication's splits and rows
    (`landslide.train.select_unit_rows`), early stopping on its own D0 inner-val rows. Defaults to the real files."""
    paths = paths or Paths()
    if meta is None:
        meta = pd.read_csv(paths.meta_csv)
    if splits is None:
        splits = json.loads(paths.splits_json.read_text(encoding="utf-8"))
    if data is None:
        data = paths.patches_npy
    data = Path(data) if isinstance(data, (str, Path)) else data
    r = select_unit_rows(run, meta, dict(splits))
    recipe = resolve(dict(icfg), "R0")
    tests = {"test": PatchSet("D0", data, meta, r.test)} if len(r.test) else {}
    return UnitSpec(f"{run}_s{seed}", "R0", run, int(seed), recipe, PatchSet("D0", data, meta, r.train),
                    PatchSet("D0", data, meta, r.val), tests, protocol="replication")
