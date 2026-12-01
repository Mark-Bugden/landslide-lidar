"""The improvement night runner (task I-05; `configs/improve.json` `nights`, `runner`, `smoke`).

`scripts/run_improve.py --night {1,2,3}` runs one night, built on the replication runner's parts
(`landslide.runner`: environment, wall-clock `Deadline`, statuses, atomic JSON; `landslide.preflight`; `winawake`):

- **Preflight** (`landslide.improve.preflight`, < 60 s; any problem exits with code 2), then the network is blocked
  and Windows is kept awake.
- **Night 1** (screening): every configuration x outer folds 0, 1 x seed 0; inner metrics only.
- **Night 2** (confirmation): R0 and the committed shortlist x 5 outer folds x seeds 1, 2, with outer-test
  predictions. As soon as a fold's units are done, its 3 dev sheets are scored by each configuration's models of
  that fold (`landslide.improve.detect.score_sheets`). Nothing outer is evaluated (GI-3).
- **Night 3** (final): the configuration of the committed selection on run `final` x seeds 0, 1, 2, then the 20
  reserved sheets scored once by its seed ensemble. The preflight refuses Night 3 without the committed selection
  and final pre-registration (GI-3); the scores are evaluated afterwards (I-09) by the pre-registered rule.

Units run in the order outer fold, configuration (list order), seed, each with `landslide.improve.train.train_unit`
into `<runs>/<configuration>_<run>_s<seed>/`.

**Resume.** A unit with `done.json` is skipped and never overwritten (one trained under another improve config
counts as missing); a failed or interrupted unit, or one that left no status file, is trained again from scratch.
A finished unit without the outer-test predictions the night needs (one trained earlier without them, e.g. by
another night) gets them from its kept weights (`train.add_test_predictions`, I-06). Score files that are up to
date are kept. **Cap.** From start + `runner.wall_clock_h` - `runner.eval_reserve_min` no unit or sheet starts, and a
running unit stops at its next check; run the same command again to continue.
**Smoke** (`--smoke`): a seeded subset of D1's storage chunks and the replication's D0 smoke subset, at most
`smoke.check_limit` checks per unit, `smoke.outer_folds`, `smoke.seeds[night]`, `smoke.configurations[night]`, one
dev sheet per fold; everything under `data/improve/smoke/`. Night 3's smoke scores a dev sheet, never a reserved
sheet.

The summary, `<results>/night<n>_summary.json` (`results/improve/` or the smoke directory), is rewritten after
every step. It holds durations but no timestamps; the log file under `<logs>/` holds the times. This module never
imports torch at import time, so `main()` sets `CUBLAS_WORKSPACE_CONFIG` and `TORCH_HOME` first.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from landslide import preflight as PF
from landslide.config import load_config
from landslide.improve.config import configuration_names, improve_hash, load_improve_config, resolve
from landslide.improve.paths import ImprovePaths
from landslide.logs import get_logger, setup_logging
from landslide.paths import REPO_ROOT, Paths
from landslide.runner import (ABORTED, DONE, EXIT_ABORTED, EXIT_ERROR, EXIT_OK, EXIT_PREFLIGHT, FAILED,
                              FINISHED_UNIT, INTERRUPTED, MARKERS, NOT_STARTED, SKIPPED, Deadline, _attach_warnings,
                              _close_logging, _git, _read_json, prepare_environment, write_json_atomic)
from landslide.winawake import keep_awake

log = get_logger("improve.runner")

SCHEMA_VERSION = 1
NIGHTS = (1, 2, 3)
#: Statuses of a scored sheet.
SCORED, SCORE_SKIPPED = "done", "skipped"


class PlanError(ValueError):
    """The night cannot be planned (a missing or invalid shortlist, selection or pre-registration)."""


# ======================================================================================================================
# The night's plan
# ======================================================================================================================


@dataclass(frozen=True)
class NightPlan:
    night: int
    smoke: bool
    configurations: tuple[str, ...]
    runs: tuple[str, ...]
    seeds: tuple[int, ...]
    with_test: bool
    dev_sheets: dict[str, tuple[str, ...]] = field(default_factory=dict)  # run -> dev sheets scored after it
    reserved_sheets: tuple[str, ...] = ()                                # Night 3 (full) only
    check_limit: int | None = None
    gate_files: tuple[Path, ...] = ()                                    # must be committed (full mode)

    def units(self) -> list[tuple[str, str, int]]:
        return [(c, r, s) for r in self.runs for c in self.configurations for s in self.seeds]

    @property
    def scored_sheets(self) -> list[str]:
        return sorted({s for v in self.dev_sheets.values() for s in v} | set(self.reserved_sheets))

    def describe(self) -> str:
        what = f"Night {self.night}{' (smoke)' if self.smoke else ''}: {len(self.units())} units ("
        what += f"{', '.join(self.configurations)} x {', '.join(self.runs)} x seeds {list(self.seeds)})"
        if self.dev_sheets:
            what += f", {len(self.scored_sheets)} dev sheet(s)" if not self.reserved_sheets else ""
        if self.reserved_sheets:
            what += f", the {len(self.reserved_sheets)} reserved sheets"
        return what

    def to_dict(self) -> dict[str, Any]:
        return {"night": self.night, "smoke": self.smoke, "configurations": list(self.configurations),
                "runs": list(self.runs), "seeds": list(self.seeds), "with_test": self.with_test,
                "dev_sheets": {k: list(v) for k, v in self.dev_sheets.items()},
                "reserved_sheets": list(self.reserved_sheets), "check_limit": self.check_limit,
                "n_units": len(self.units()), "order": "outer fold, configuration (list order), seed"}


def _rel(root: Path, p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(p).as_posix()


def read_shortlist(icfg: Mapping[str, Any], path: Path) -> list[str]:
    """The committed shortlist (`selection.shortlist`, I-07): R0 first, then up to `shortlist_size` others."""
    if not path.is_file():
        raise PlanError(f"{path.name} is missing: Night 2 runs the shortlist that I-07 commits after Night 1")
    sl = list(json.loads(path.read_text(encoding="utf-8")).get("shortlist") or [])
    names = configuration_names(dict(icfg))
    ref = icfg["selection"]["guard"]["reference"]
    if not sl or sl[0] != ref or len(set(sl)) != len(sl) or any(k not in names for k in sl) \
            or len(sl) > 1 + int(icfg["selection"]["shortlist_size"]):
        raise PlanError(f"{path.name}: the shortlist {sl} must start with {ref} and list at most "
                        f"{icfg['selection']['shortlist_size']} other known configurations")
    return sl


def read_selection(icfg: Mapping[str, Any], path: Path) -> str:
    """The configuration chosen at the selection freeze (I-08). R0 means no new model: Night 3 has nothing to do."""
    if not path.is_file():
        raise PlanError(f"{path.name} is missing: Night 3 trains the configuration of the selection freeze (I-08)")
    chosen = json.loads(path.read_text(encoding="utf-8")).get("chosen")
    if chosen not in configuration_names(dict(icfg)):
        raise PlanError(f"{path.name}: unknown chosen configuration {chosen!r}")
    if chosen == icfg["selection"]["guard"]["reference"]:
        raise PlanError(f"{path.name} chose {chosen}: there is no new model, so there is no Night 3")
    return str(chosen)


def night_plan(icfg: Mapping[str, Any], night: int, smoke: bool, ipaths: ImprovePaths,
               splits: Mapping[str, Any] | None = None) -> NightPlan:
    """The night's configurations, runs, seeds and sheets (`nights`, `smoke`)."""
    if night not in NIGHTS:
        raise PlanError(f"night must be one of {NIGHTS}")
    root = ipaths.base.root
    n = icfg["nights"][str(night)]
    sm = icfg["smoke"]
    if splits is None:
        if not ipaths.splits_json.is_file():
            raise PlanError(f"{_rel(root, ipaths.splits_json)} is missing")
        splits = json.loads(ipaths.splits_json.read_text(encoding="utf-8"))
    gates: list[Path] = []
    if smoke:
        cs = sm["configurations"][str(night)]
        configs = configuration_names(dict(icfg)) if cs == "all" else list(cs)
        seeds = [int(s) for s in sm["seeds"][str(night)]]
        folds = [int(k) for k in sm["outer_folds"]]
    else:
        seeds = [int(s) for s in icfg["seeds"][n["seeds"]]]
        if night == 1:
            configs = configuration_names(dict(icfg))
        elif night == 2:
            p = root / icfg["paths"]["shortlist"]
            configs, gates = read_shortlist(icfg, p), [p]
        else:
            p, q = root / icfg["paths"]["selection"], root / icfg["paths"]["final_preregistration"]
            configs = [read_selection(icfg, p)]
            if not q.is_file():
                raise PlanError(f"{_rel(root, q)} is missing: the final check is pre-registered before Night 3 (I-08)")
            gates = [p, q]
        folds = [int(k) for k in n.get("outer_folds", [])]
    unknown = [k for k in configs if k not in configuration_names(dict(icfg))]
    if unknown:
        raise PlanError(f"unknown configurations {unknown}")
    order = {k: i for i, k in enumerate(configuration_names(dict(icfg)))}
    configs = sorted(configs, key=order.__getitem__)
    dev: dict[str, tuple[str, ...]] = {}
    reserved: tuple[str, ...] = ()
    k_dev = int(sm["dev_sheets"]) if smoke else None
    if night == 3:
        runs = ["final"]
        if smoke:  # a dev sheet stands in for the reserved sheets, which no smoke test may score
            dev["final"] = tuple(splits["dev_sheets"][str(folds[0])][:1])
        else:
            reserved = tuple(sorted(set(splits["reserved"]["flysch"]) | set(splits["reserved"]["nonflysch"])))
    else:
        runs = [f"outer_{k}" for k in folds]
        if night == 2:
            dev = {f"outer_{k}": tuple(splits["dev_sheets"][str(k)][:k_dev]) for k in folds}
    return NightPlan(night=night, smoke=smoke, configurations=tuple(configs), runs=tuple(runs), seeds=tuple(seeds),
                     with_test=night == 2, dev_sheets=dev, reserved_sheets=reserved,
                     check_limit=int(sm["check_limit"]) if smoke else None, gate_files=tuple(gates))


def unit_name(configuration: str, run: str, seed: int) -> str:
    return f"{configuration}_{run}_s{seed}"


# ======================================================================================================================
# Smoke subset
# ======================================================================================================================


def smoke_d1_rows(icfg: Mapping[str, Any], n_rows: int) -> tuple[np.ndarray, dict[str, Any]]:
    """`smoke.d1_rule`: the rows of a seeded share of D1's storage chunks."""
    sm = icfg["smoke"]
    chunk = int(icfg["loader"]["chunk_rows"])
    n_chunks = math.ceil(n_rows / chunk)
    k = max(1, int(math.floor(float(sm["d1_chunk_frac"]) * n_chunks + 0.5)))
    rng = np.random.default_rng(np.random.SeedSequence([int(sm["seed"]), int(sm["stream"])]))
    chosen = np.sort(rng.choice(n_chunks, size=min(k, n_chunks), replace=False))
    rows = (chosen[:, None] * chunk + np.arange(chunk)).ravel()
    rows = rows[rows < n_rows]
    return rows, {"rule": sm["d1_rule"], "n_chunks": int(n_chunks), "n_chunks_chosen": int(chosen.size),
                  "n_rows": int(rows.size), "n_rows_total": int(n_rows)}


# ======================================================================================================================
# Backend: the work the runner orchestrates (tests substitute a fake)
# ======================================================================================================================


class Backend:
    """Calls into training (I-03) and detection (I-04). The keyword arguments replace the real data, devices and
    weights for tests on synthetic data."""

    def __init__(self, device: Any = None, weights: Mapping[str, Path] | None = None,
                 splits: Mapping[str, Any] | None = None, d0: tuple[Any, pd.DataFrame] | None = None,
                 d1: tuple[Any, pd.DataFrame] | None = None, base_paths: Paths | None = None):
        self.device = device
        self.weights = dict(weights or {})
        self.splits, self.d0, self.d1 = splits, d0, d1
        self.base_paths = base_paths
        self._inputs: dict[tuple[str, ...], Any] = {}

    # ---- data ----
    def load(self, icfg: Mapping[str, Any], ipaths: ImprovePaths, needs_d0: bool) -> None:
        if self.splits is None:
            self.splits = json.loads(ipaths.splits_json.read_text(encoding="utf-8"))
        if self.d1 is None:
            self.d1 = (ipaths.d1 / "patches.npy", pd.read_csv(ipaths.d1 / "meta.csv"))
        if needs_d0 and self.d0 is None:
            bp = self.base_paths or ipaths.base
            self.d0 = (bp.patches_npy, pd.read_csv(bp.meta_csv))

    def smoke_keep(self, icfg: Mapping[str, Any], base: Mapping[str, Any]) -> tuple[dict[str, np.ndarray],
                                                                                     dict[str, Any]]:
        from landslide.runner import smoke_subset

        rows1, info1 = smoke_d1_rows(icfg, len(self.d1[1]))
        keep, info = {"D1": rows1}, {"D1": info1}
        if self.d0 is not None:
            mask, info0 = smoke_subset(base, self.d0[1])
            keep["D0"], info["D0"] = np.flatnonzero(mask), info0
        return keep, info

    # ---- training ----
    def train(self, configuration: str, run: str, seed: int, icfg: Mapping[str, Any], base: Mapping[str, Any],
              ipaths: ImprovePaths, out_dir: Path, *, with_test: bool, keep: Mapping[str, np.ndarray] | None,
              check_limit: int | None, should_stop: Callable[[], bool], show_progress: bool) -> dict[str, Any]:
        from landslide.improve.train import train_unit
        from landslide.improve.units import protocol_unit

        spec = protocol_unit(configuration, run, seed, icfg, ipaths=ipaths, splits=self.splits, d0=self.d0,
                             d1=self.d1, with_test=with_test, keep=keep)
        return train_unit(spec, icfg, base, out_dir, weights_path=self.weights.get(spec.recipe["arch"]),
                          paths=self.base_paths or ipaths.base, device=self.device, should_stop=should_stop,
                          check_limit=check_limit, norm_cache=ipaths.out_root / "norm", show_progress=show_progress)

    def add_tests(self, configuration: str, run: str, seed: int, icfg: Mapping[str, Any], base: Mapping[str, Any],
                  ipaths: ImprovePaths, out_dir: Path, *, keep: Mapping[str, np.ndarray] | None,
                  show_progress: bool) -> dict[str, Any]:
        """The outer-test predictions of a finished unit that has none, from its kept weights."""
        from landslide.improve.train import add_test_predictions
        from landslide.improve.units import protocol_unit

        spec = protocol_unit(configuration, run, seed, icfg, ipaths=ipaths, splits=self.splits, d0=self.d0,
                             d1=self.d1, with_test=True, keep=keep)
        return add_test_predictions(spec, icfg, base, out_dir, device=self.device, show_progress=show_progress)

    # ---- scoring ----
    def load_models(self, run_dirs: Sequence[Path], icfg: Mapping[str, Any], base: Mapping[str, Any]) -> list[Any]:
        """The seed models of finished units (best.pt and norm.json), in eval mode on the device."""
        import torch

        from landslide.improve.model import load
        from landslide.predict import Normaliser
        from landslide.stage2 import SeedModel

        dev = torch.device(self.device) if self.device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        ihash = improve_hash(dict(icfg))
        out = []
        for d in run_dirs:
            model, info = load(d / "best.pt", base, icfg, map_location=dev)
            if info.get("improve_config_hash") != ihash:
                raise ValueError(f"{d / 'best.pt'} was trained under improve config "
                                 f"{str(info.get('improve_config_hash'))[:12]}, not {ihash[:12]}")
            out.append(SeedModel(seed=int(info["seed"]), model=model, norm=Normaliser.from_json(d / "norm.json")))
        return out

    def inputs(self, base: Mapping[str, Any], sheets: Sequence[str], reserved: bool) -> Any:
        """Stage-2 inputs of the sheets: `detect.dev_inputs` for dev sheets, `stage2.load_inputs` for the
        reserved ones (Night 3)."""
        key = tuple(sorted(sheets))
        if key not in self._inputs:
            from landslide import stage2 as S2
            from landslide.improve import detect as D

            bp = self.base_paths or Paths()
            self._inputs[key] = (S2.load_inputs(base, bp, list(key)) if reserved
                                 else D.dev_inputs(base, bp, list(key)))
        return self._inputs[key]

    def score_sheet(self, base: Mapping[str, Any], inputs: Any, sheet: str, models: Mapping[str, Sequence[Any]],
                    out_dir: Path, tag: str, allow_reserved: bool, show_progress: bool) -> dict[str, Any]:
        from landslide.improve import detect as D

        one = dataclasses.replace(inputs, sheets=inputs.sheets.loc[inputs.sheets["sheet"] == sheet]
                                  .reset_index(drop=True))
        info = D.score_sheets(base, one, models, out_dir, tag=tag, allow_reserved=allow_reserved,
                              show_progress=show_progress)
        return info["sheets"][sheet]

    def release(self, models: Any) -> None:
        del models
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - releasing memory never stops the run
            pass


# ======================================================================================================================
# The runner
# ======================================================================================================================


UNIT_FIELDS = ("best_check", "best_epoch", "best_val_auc", "best_matched_pair_auc", "best_background_auc",
               "best_selection_score", "checks_run", "steps_run", "stop_reason", "seconds", "load_s", "norm_s",
               "train_s", "eval_s", "predict_s", "data_wait_s", "evaluations", "train_rows_per_s", "eval_images_per_s",
               "peak_gpu_mem_gb", "n_train", "n_val", "n_test", "train_dataset")


@dataclass
class RunOptions:
    night: int
    smoke: bool = False
    max_hours: float | None = None
    show_progress: bool = True


class Runner:
    """One invocation of a night after a passed preflight."""

    def __init__(self, icfg: Mapping[str, Any], base: Mapping[str, Any], ipaths: ImprovePaths, opts: RunOptions,
                 backend: Backend, plan: NightPlan, *, deadline: Deadline,
                 preflight: PF.PreflightReport | None = None, log_file: Path | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.icfg, self.base, self.ipaths, self.opts = icfg, base, ipaths, opts
        self.backend, self.plan, self.deadline, self.clock = backend, plan, deadline, clock
        self.t0 = deadline.start
        self.ihash = improve_hash(dict(icfg))
        self.keep: dict[str, np.ndarray] | None = None
        self.units: dict[str, dict[str, Any]] = {}
        root = ipaths.base.root
        commit = _git(root, "rev-parse", "HEAD")
        dirty = _git(root, "status", "--porcelain", "--untracked-files=no")
        prev = _read_json(self.summary_path)
        earlier: list[dict[str, Any]] = []
        if prev and prev.get("schema_version") == SCHEMA_VERSION and prev.get("smoke") == opts.smoke:
            earlier = list(prev.get("previous_invocations") or []) + [
                {k: prev.get(k) for k in ("status", "git_commit", "wall_seconds", "missing_units")}]
        info = preflight.info if preflight is not None else {}
        self.summary: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION, "task": "I-05", "night": opts.night, "smoke": opts.smoke,
            "status": "running", "wall_seconds": None, "improve_config_hash": self.ihash,
            "frozen_hash": info.get("frozen_hash"), "freeze_commit": info.get("freeze_commit"),
            "git_commit": commit, "git_dirty": None if dirty is None else bool(dirty),
            # the folder only: the log's name carries the start time, and tracked results hold no timestamps (I-07)
            "log_dir": None if log_file is None else _rel(root, log_file.parent),
            "cap": {"wall_clock_h": round(deadline.cap_s / 3600, 4),
                    "source": "--max-hours" if opts.max_hours is not None else "runner.wall_clock_h",
                    "eval_reserve_min": round(deadline.reserve_s / 60, 2), "reached": False},
            "preflight": preflight.to_dict() if preflight is not None else None,
            "plan": plan.to_dict(), "smoke_subset": None, "units": self.units,
            "scoring": {"dev": {}, "final": {}}, "missing_units": None, "missing_scores": None,
            "measurements": {}, "previous_invocations": earlier,
        }

    # ---- bookkeeping ----
    @property
    def summary_path(self) -> Path:
        return self.ipaths.results / f"night{self.opts.night}_summary.json"

    def save(self) -> None:
        self.summary["cap"]["reached"] = self.deadline.reached
        self.summary["wall_seconds"] = round(self.clock() - self.t0, 1)
        try:
            write_json_atomic(self.summary_path, self.summary)
        except Exception:  # noqa: BLE001 - the summary must never stop the run
            log.exception("could not write %s", self.summary_path)

    def run_dir(self, configuration: str, run: str, seed: int) -> Path:
        return self.ipaths.runs / unit_name(configuration, run, seed)

    # ---- the work ----
    def run(self) -> int:
        p = self.plan
        needs_d0 = any(resolve(dict(self.icfg), k)["dataset"] == "D0" for k in p.configurations)
        self.backend.load(self.icfg, self.ipaths, needs_d0)
        if p.smoke:
            self.keep, info = self.backend.smoke_keep(self.icfg, self.base)
            self.summary["smoke_subset"] = info
        self.save()
        log.info("%s; cap %.2f h, work until %.2f h", p.describe(), self.deadline.cap_s / 3600,
                 (self.deadline.work_until - self.t0) / 3600)
        units = p.units()
        i = 0
        for run in p.runs:
            for c in p.configurations:
                for s in p.seeds:
                    i += 1
                    self.unit(c, run, s, i, len(units))
            if run in p.dev_sheets:
                self.score(run, p.dev_sheets[run], "dev" if p.night == 2 else "final", reserved=False)
        if p.reserved_sheets:
            self.score("final", p.reserved_sheets, "final", reserved=True)
        return self.finish()

    def unit(self, configuration: str, run: str, seed: int, i: int, n: int) -> None:
        name = unit_name(configuration, run, seed)
        d = self.run_dir(configuration, run, seed)
        rec: dict[str, Any] = {"configuration": configuration, "run": run, "seed": seed}
        present = [m for m in MARKERS if (d / m).exists()]
        if "done.json" in present:
            done = _read_json(d / "done.json") or {}
            rec.update(status=SKIPPED, **{k: done.get(k) for k in UNIT_FIELDS})
            if done.get("improve_config_hash") != self.ihash:
                rec["problem"] = (f"done.json carries improve config {str(done.get('improve_config_hash'))[:12]}, "
                                  f"not {self.ihash[:12]}; it is never overwritten and counts as missing")
                log.error("%s: %s", name, rec["problem"])
            log.info("[%d/%d] %s: done.json exists, skipped", i, n, name)
            if "problem" not in rec and self.plan.with_test and not (d / "preds_test.csv").exists():
                self._add_tests(configuration, run, seed, d, rec, name)
            self._record(name, rec)
            return
        if present:
            prev = _read_json(d / present[0]) or {}
            rec["previous_attempt"] = {"status": present[0].removesuffix(".json"), "error": prev.get("error"),
                                       "checks_completed": prev.get("checks_completed")}
            log.warning("[%d/%d] %s: the previous attempt ended %s; training it again from scratch", i, n, name,
                        rec["previous_attempt"]["status"])
        elif (d / "history.csv").exists() or (d / "inner_log.csv").exists():
            rec["previous_attempt"] = {"status": "no status file (stopped during training)"}
            log.warning("[%d/%d] %s: a previous attempt left no status file; training it again", i, n, name)
        if self.deadline.over():
            rec.update(status=NOT_STARTED, reason="wall-clock cap reached before the unit started")
            log.warning("[%d/%d] %s: not started (wall-clock cap)", i, n, name)
            self._record(name, rec)
            return
        log.info("[%d/%d] %s: training (%.2f h left before the reserve)", i, n, name, self.deadline.remaining_s() / 3600)
        t = self.clock()
        rec["status"] = ABORTED  # until the call returns; a Ctrl-C leaves it so
        self.units[name] = rec
        try:
            res = self.backend.train(configuration, run, seed, self.icfg, self.base, self.ipaths, d,
                                     with_test=self.plan.with_test, keep=self.keep,
                                     check_limit=self.plan.check_limit, should_stop=self.deadline.over,
                                     show_progress=self.opts.show_progress)
        except Exception as e:  # noqa: BLE001 - one unit never stops the run
            log.exception("[%d/%d] %s failed; moving on to the next unit", i, n, name)
            rec.update(status=FAILED, error=f"{type(e).__name__}: {e}", seconds=round(self.clock() - t, 1))
        else:
            st = res.get("status")
            if st == "done":
                rec.update(status=DONE, **{k: res.get(k) for k in UNIT_FIELDS})
                log.info("[%d/%d] %s done in %.0f s: inner selection score %.4f", i, n, name,
                         self.clock() - t, res.get("best_selection_score") or math.nan)
            elif st == "interrupted":
                rec.update(status=INTERRUPTED, checks_completed=res.get("checks_completed"),
                           reason="wall-clock cap (stopped at a check)", seconds=round(self.clock() - t, 1))
                log.warning("[%d/%d] %s interrupted by the cap after %s check(s)", i, n, name,
                            res.get("checks_completed"))
            else:
                rec.update(status=FAILED, error=f"train_unit returned status {st!r}")
                log.error("[%d/%d] %s: %s", i, n, name, rec["error"])
        self._record(name, rec)

    def _add_tests(self, configuration: str, run: str, seed: int, d: Path, rec: dict[str, Any], name: str) -> None:
        """A finished unit without the night's outer-test predictions (Night 1 trained it without them): write them
        from its kept weights. Until they exist the unit counts as missing, and the next invocation tries again."""
        if self.deadline.over():
            rec["problem"] = "outer-test predictions missing; not added: wall-clock cap"
            log.warning("%s: %s", name, rec["problem"])
            return
        log.info("%s: finished without outer-test predictions; adding them from its kept weights", name)
        try:
            added = self.backend.add_tests(configuration, run, seed, self.icfg, self.base, self.ipaths, d,
                                           keep=self.keep, show_progress=self.opts.show_progress)
        except Exception as e:  # noqa: BLE001 - one unit never stops the run
            log.exception("%s: adding the outer-test predictions failed", name)
            rec["problem"] = f"outer-test predictions missing; adding them failed: {type(e).__name__}: {e}"
        else:
            rec.update(n_test=added.get("n_test"), test_predictions={"added_from": added.get("from"),
                                                                     "seconds": added.get("seconds")})

    def _record(self, name: str, rec: dict[str, Any]) -> None:
        self.units[name] = rec
        self.summary["measurements"] = self._measurements()
        self.save()

    def _finished(self, name: str) -> bool:
        r = self.units.get(name, {})
        return r.get("status") in FINISHED_UNIT and "problem" not in r

    def score(self, run: str, sheets: Sequence[str], kind: str, reserved: bool) -> None:
        """Score `sheets` with each configuration's seed ensemble of `run` (only configurations whose seeds are all
        finished)."""
        out = self.ipaths.stage2 / kind
        rec = self.summary["scoring"][kind].setdefault(run, {"sheets": {}})
        ready = [c for c in self.plan.configurations
                 if all(self._finished(unit_name(c, run, s)) for s in self.plan.seeds)]
        rec["configurations"] = ready
        rec["not_ready"] = [c for c in self.plan.configurations if c not in ready]
        if rec["not_ready"]:
            log.warning("%s: no %s scores for %s (not every seed finished)", run, kind, rec["not_ready"])
        if not ready:
            self.save()
            return
        models: dict[str, list[Any]] = {}
        try:
            for c in ready:
                models[c] = self.backend.load_models([self.run_dir(c, run, s) for s in self.plan.seeds], self.icfg,
                                                     self.base)
            inputs = self.backend.inputs(self.base, sheets, reserved)
        except Exception as e:  # noqa: BLE001
            log.exception("%s: the models or the sheets could not be loaded", run)
            rec["error"] = f"{type(e).__name__}: {e}"
            self.backend.release(models)
            self.save()
            return
        for sheet in sheets:
            if self.deadline.over():
                rec["sheets"][sheet] = {"status": NOT_STARTED, "reason": "wall-clock cap"}
                continue
            log.info("%s: scoring %s sheet %s with %s", run, kind, sheet, ", ".join(ready))
            try:
                rec["sheets"][sheet] = self.backend.score_sheet(self.base, inputs, sheet, models, out, self.ihash,
                                                                reserved, self.opts.show_progress)
            except Exception as e:  # noqa: BLE001 - one sheet never stops the run
                log.exception("%s: scoring %s failed; moving on", run, sheet)
                rec["sheets"][sheet] = {"status": FAILED, "error": f"{type(e).__name__}: {e}"}
            self.summary["measurements"] = self._measurements()
            self.save()
        self.backend.release(models)

    def _measurements(self) -> dict[str, Any]:
        """Speeds of the finished units by dataset and network, and of the scored sheets (for I-06)."""
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in self.units.values():
            if r.get("status") == DONE:
                key = f"{resolve(dict(self.icfg), r['configuration'])['dataset']}/" \
                      f"{resolve(dict(self.icfg), r['configuration'])['arch']}"
                groups.setdefault(key, []).append(r)

        def mean(rs: list[dict[str, Any]], k: str) -> float | None:
            v = [float(r[k]) for r in rs if r.get(k) is not None]
            return round(float(np.mean(v)), 2) if v else None

        units = {k: {"n": len(rs), **{f: mean(rs, f) for f in ("seconds", "train_s", "eval_s", "data_wait_s",
                                                              "train_rows_per_s", "eval_images_per_s",
                                                              "checks_run", "peak_gpu_mem_gb")}}
                 for k, rs in sorted(groups.items())}
        sheets = [s for kind in self.summary["scoring"].values() for r in kind.values()
                  for s in r.get("sheets", {}).values() if s.get("status") == SCORED]
        rates = [v["windows_per_s_per_seed"] for s in sheets for v in s.get("scorers", {}).values()
                 if v.get("windows_per_s_per_seed")]
        return {"units": units, "scoring": {"sheets": len(sheets),
                                            "windows_per_s_per_seed": round(float(np.mean(rates)), 1) if rates else None,
                                            "channels_s": round(float(np.mean([s["channels_s"] for s in sheets])), 2)
                                            if sheets else None}}

    def finish(self) -> int:
        missing = sorted(n for n in (unit_name(c, r, s) for c, r, s in self.plan.units()) if not self._finished(n))
        miss_scores = sorted(f"{kind}:{run}:{sheet}" for kind, runs in self.summary["scoring"].items()
                             for run, r in runs.items() for sheet, s in r.get("sheets", {}).items()
                             if s.get("status") not in (SCORED, SCORE_SKIPPED))
        for kind, runs in self.summary["scoring"].items():
            for run, r in runs.items():
                if r.get("not_ready") or r.get("error"):
                    miss_scores.append(f"{kind}:{run}:{','.join(r.get('not_ready') or [])}{r.get('error') or ''}")
        cap = self.deadline.reached
        self.summary.update(missing_units=missing, missing_scores=sorted(miss_scores),
                            status="stopped_at_cap" if cap else "finished")
        self.save()
        log.info("NIGHT %d %s: %d of %d units finished", self.opts.night, "STOPPED AT THE CAP" if cap else "FINISHED",
                 len(self.plan.units()) - len(missing), len(self.plan.units()))
        if missing or miss_scores:
            log.warning("not finished (run the same command again to continue): %s",
                        ", ".join(missing + sorted(miss_scores)))
        log.info("summary: %s", _rel(self.ipaths.base.root, self.summary_path))
        return EXIT_OK

    def abort(self, why: str, status: str) -> None:
        self.summary.update(status=status, abort_reason=why)
        self.save()


# ======================================================================================================================
# Command line
# ======================================================================================================================


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="run_improve.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--night", type=int, choices=NIGHTS, required=True, help="1 screening, 2 confirmation, 3 final")
    ap.add_argument("--smoke", action="store_true", help="smoke test on a small subset; writes only under "
                                                         "data/improve/smoke/")
    ap.add_argument("--dry-run", action="store_true", help="run the preflight checks only, then exit")
    ap.add_argument("--max-hours", type=float, default=None, help="wall-clock cap in hours (default "
                                                                   "runner.wall_clock_h)")
    ap.add_argument("--no-progress", action="store_true", help="no progress bars on the console")
    ap.add_argument("--root", type=Path, default=None, help=argparse.SUPPRESS)  # tests: another repository root
    args = ap.parse_args(argv)
    if args.max_hours is not None and not (args.max_hours > 0 and math.isfinite(args.max_hours)):
        ap.error("--max-hours must be a positive number")
    return args


def main(argv: Sequence[str] | None = None, *, backend: Backend | None = None,
         preflight: Callable[..., tuple[PF.PreflightReport, NightPlan | None]] | None = None,
         clock: Callable[[], float] = time.monotonic, icfg: Mapping[str, Any] | None = None,
         base: Mapping[str, Any] | None = None) -> int:
    """A night. Exit codes as the replication runner: 0 finished (or dry run passed), 2 preflight failed, 1 runner
    error, 130 Ctrl-C. The keyword arguments replace the real backend, preflight, clock and configs (tests)."""
    args = parse_args(argv)
    root = args.root.resolve() if args.root is not None else REPO_ROOT
    bpaths = Paths(root=root)
    ipaths = ImprovePaths(smoke=args.smoke, base=bpaths)
    prepare_environment(bpaths)  # before anything imports torch
    t_start = clock()
    log_file = ipaths.logs / f"night{args.night}_{datetime.now():%Y%m%d_%H%M%S}.log"
    logger = setup_logging(log_file)
    wl = _attach_warnings(logger.handlers)
    try:
        log.info("improvement night %d (%s%s) in %s; log %s", args.night, "smoke" if args.smoke else "full run",
                 ", dry run" if args.dry_run else "", root, log_file.name)
        try:
            icfg = icfg if icfg is not None else load_improve_config(root / "configs" / "improve.json")
            base = base if base is not None else load_config(root / "configs" / "landslide.json")
        except Exception as e:  # noqa: BLE001
            log.error("PREFLIGHT FAILED: the configs cannot be read: %s: %s", type(e).__name__, e)
            return EXIT_PREFLIGHT
        if preflight is None:
            from landslide.improve.preflight import run_preflight as preflight
        report, plan = preflight(icfg, base, ipaths, args.night, args.smoke, clock=clock, t_start=t_start)
        for chk in report.checks:
            (log.info if chk.ok else (log.error if chk.fatal else log.warning))(
                "preflight %-11s %s %s", chk.name, "ok  " if chk.ok else ("FAIL" if chk.fatal else "warn"), chk.detail)
        if not report.ok or plan is None:
            log.error("%s", report.message())
            return EXIT_PREFLIGHT
        log.info("%s", report.message())
        if args.dry_run:
            log.info("dry run: preflight only, nothing trained")
            return EXIT_OK
        cap_h = float(args.max_hours) if args.max_hours is not None else float(icfg["runner"]["wall_clock_h"])
        deadline = Deadline(start=t_start, cap_s=cap_h * 3600.0,
                            reserve_s=float(icfg["runner"]["eval_reserve_min"]) * 60.0, clock=clock)
        opts = RunOptions(night=args.night, smoke=args.smoke, max_hours=args.max_hours,
                          show_progress=not args.no_progress)
        runner = Runner(icfg, base, ipaths, opts, backend or Backend(base_paths=bpaths), plan, deadline=deadline,
                        preflight=report, log_file=log_file, clock=clock)
        with PF.offline(), keep_awake():
            try:
                return runner.run()
            except KeyboardInterrupt:
                log.error("stopped by the user (Ctrl-C); run the same command again to resume")
                runner.abort("KeyboardInterrupt", "aborted")
                return EXIT_ABORTED
            except Exception as e:  # noqa: BLE001
                log.exception("the runner failed")
                runner.abort(f"{type(e).__name__}: {e}", "error")
                return EXIT_ERROR
    finally:
        _close_logging(wl)
