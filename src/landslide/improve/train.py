"""Training of one improvement unit (task I-03; `configs/improve.json` `recipe_keys`, `evaluation`, `training`).

`train_unit(spec, icfg, base, out_dir)` trains the unit described by a `landslide.improve.units.UnitSpec` (its recipe
and rows) and writes:

- `norm.json`: per-channel float64 mean and std over the training rows, as the model sees them;
- `history.csv`: one row per early-stopping check (step, epoch, lr, train_loss, train_auc, val_loss, val_auc and the
  inner metrics). With R0's recipe the checks fall at epoch ends, as in the replication's `history.csv`;
- `inner_log.csv`: one row per logging point, every `evaluation.log_every_epochs` (a quarter epoch), with the same
  metrics and timings;
- `best.pt` (the kept check's weights), `preds_val.csv` (evaluation rows) and `preds_<name>.csv` for each test set
  (`id`, `prob`, 8-view TTA). Test predictions are written, never scored (GI-3);
- `done.json`, or `failed.json` / `interrupted.json`, as in `landslide.train`.

`add_test_predictions` writes a finished unit's missing `preds_<name>.csv` later, from its kept weights (I-06).

**The switches** (recipe keys, every one off in R0):
- step-based schedule: linear warm-up over floor(warmup_epochs x steps/epoch) steps, cosine to 0 at the last step of
  max_epochs; early-stopping checks after global steps floor(j x check_every_epochs x steps/epoch), patience in
  checks (`landslide.train.LRSchedule`, `EarlyStopping`);
- quarter-epoch logging: the inner metrics after global steps floor(j x log_every_epochs x steps/epoch), in eval mode
  without touching any random generator, then back to training mode, so logging never changes training;
- head dropout (`landslide.improve.model`), ResNet-34 (`arch`);
- translation (crops at offset centre + (dy, dx)) and Gaussian noise after normalisation;
- the dataset: D0 keeps the replication's GPU-resident data path (`GpuSource`), D1 streams from the memmap
  (`StreamSource`, `landslide.improve.stream`), uniformly or with stratum_sqrt weights.

**Random numbers.** python, numpy and torch are seeded with the unit's seed (`landslide.train.seed_everything`), so
the head's initialisation and dropout follow the replication. D0's order and D4 draws come from
`default_rng(seed)`, as in the replication. D1's order, D4, shift and noise draws each have their own stream
(`training.streams`), so two configurations with the same seed see the same batches and the same D4 transforms
unless their recipes differ in that very step.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import traceback
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from landslide import d4
from landslide.config import config_hash
from landslide.improve import crops as C
from landslide.improve import model as M
from landslide.improve.config import improve_hash
from landslide.improve.stream import PrefetchReader, batches, epoch_sequence, loader_params
from landslide.improve.units import BACKGROUND, MATCHED, POSITIVE, PatchSet, UnitSpec
from landslide.logs import get_logger, progress
from landslide.paths import Paths
from landslide.predict import Normaliser, probs_from_logits, tta_logits, tta_predict
from landslide.train import (EarlyStopping, LRSchedule, _auc, _check_train_cfg, _git_state, _now, _resolve_device,
                             _write_csv, _write_json, deterministic_mode, norm_stats, rows_to_device, seed_everything)

HISTORY_COLUMNS = ("check", "step", "epoch", "lr", "train_loss", "train_auc", "val_loss", "val_auc",
                   "matched_pair_auc", "background_auc", "selection_score", "seconds")
LOG_COLUMNS = ("step", "epoch", "check", "lr", "train_loss", "train_auc", "val_loss", "val_auc", "matched_pair_auc",
               "background_auc", "selection_score", "train_seconds", "eval_seconds")
STATUS_FILES = ("done.json", "failed.json", "interrupted.json")
OUTPUT_FILES = ("history.csv", "inner_log.csv", "best.pt", "norm.json", "preds_val.csv", "tests_added.json",
                *STATUS_FILES)
SAMPLING = ("uniform", "stratum_sqrt")

log = get_logger("improve.train")


# ======================================================================================================================
# Steps: schedule, checks, logging points
# ======================================================================================================================


@dataclass(frozen=True)
class Steps:
    """The unit's step plan. `checks` and `logs` are the global steps (1-based counts of optimiser steps) after which
    the early-stopping checks and the logging evaluations run; every check is also a logging point."""

    steps_per_epoch: int
    total: int
    warmup: int
    checks: tuple[int, ...]
    logs: tuple[int, ...]

    def epoch_of(self, step: int) -> float:
        return step / self.steps_per_epoch


def _frac(x: float) -> Fraction:
    return Fraction(str(x))


def _points(every: float, max_epochs: int, spe: int, what: str) -> list[int]:
    n = _frac(max_epochs) / _frac(every)
    if n.denominator != 1 or n < 1:
        raise ValueError(f"max_epochs {max_epochs} is not a whole number of {what} intervals of {every} epochs")
    return [math.floor(j * _frac(every) * spe) for j in range(1, int(n) + 1)]


def step_plan(recipe: Mapping[str, Any], log_every: float, steps_per_epoch: int) -> Steps:
    """Warm-up, total, check and logging steps of a recipe (`recipe_keys`; `evaluation.log_every_epochs`)."""
    spe = int(steps_per_epoch)
    if spe < 1:
        raise ValueError("steps per epoch must be >= 1")
    max_e = int(recipe["max_epochs"])
    checks = _points(float(recipe["check_every_epochs"]), max_e, spe, "check")
    if checks[0] < 1 or len(set(checks)) != len(checks):
        raise ValueError(f"{spe} steps per epoch are too few for checks every {recipe['check_every_epochs']} epochs")
    logs = sorted({s for s in _points(log_every, max_e, spe, "logging") if s >= 1} | set(checks))
    total = max_e * spe
    if checks[-1] != total:
        raise AssertionError("the last check must fall on the last step")
    warmup = math.floor(_frac(recipe["warmup_epochs"]) * spe)
    return Steps(spe, total, warmup, tuple(checks), tuple(logs))


# ======================================================================================================================
# Recipe checks and random streams
# ======================================================================================================================


def check_recipe(recipe: Mapping[str, Any], icfg: Mapping[str, Any], stored_px: int, px: int) -> None:
    """The recipe names what this module implements, and its dataset can provide its crops."""
    keys = set(icfg["recipe_keys"]) - {"order"}
    if set(recipe) != keys:
        raise KeyError(f"recipe keys {sorted(recipe)} differ from recipe_keys {sorted(keys)}")
    if recipe["dataset"] not in icfg["datasets"]:
        raise ValueError(f"unknown dataset {recipe['dataset']!r}")
    if recipe["training_rows"] != "matched_and_background":
        raise ValueError(f"training_rows {recipe['training_rows']!r} is not implemented")
    if recipe["arch"] not in icfg["weights"] or recipe["arch"] == "note":
        raise ValueError(f"arch {recipe['arch']!r} has no weights entry")
    if recipe["sampling"] not in SAMPLING:
        raise ValueError(f"sampling {recipe['sampling']!r} is not implemented (expected one of {SAMPLING})")
    t = int(recipe["translate_px"])
    if t < 0 or stored_px < px + 2 * t:
        raise ValueError(f"translate_px {t} needs stored patches of at least {px + 2 * t} px, the dataset has "
                         f"{stored_px}")
    if recipe["dataset"] == "D0" and recipe["sampling"] != "uniform":
        raise ValueError("D0 keeps the replication's data path: uniform sampling only")
    if not 0.0 <= float(recipe["head_dropout"]) < 1.0 or float(recipe["noise_std"]) < 0.0:
        raise ValueError("head_dropout must be in [0, 1) and noise_std >= 0")
    if int(recipe["batch_size"]) < 1 or int(recipe["patience_checks"]) < 1:
        raise ValueError("batch_size and patience_checks must be >= 1")


def stream_rng(icfg: Mapping[str, Any], seed: int, name: str) -> np.random.Generator:
    """`default_rng(SeedSequence([seed, training.streams[name]]))`: one of D1's training streams."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(icfg["training"]["streams"][name])]))


def noise_generator(icfg: Mapping[str, Any], seed: int, device: torch.device) -> torch.Generator:
    """A torch generator on `device` for the noise, seeded from the `noise` stream (never torch's global one)."""
    state = np.random.SeedSequence([int(seed), int(icfg["training"]["streams"]["noise"])]).generate_state(1)
    g = torch.Generator(device=device)
    g.manual_seed(int(state[0]))
    return g


def stratum_sqrt_probs(rows: np.ndarray, strata: np.ndarray) -> np.ndarray:
    """Draw probabilities over `rows`: each row weighted by 1 / sqrt(rows of its stratum), normalised."""
    s = np.asarray(strata)[rows].astype(str)
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    w = 1.0 / np.sqrt(counts[inv].astype(np.float64))
    return w / w.sum()


# ======================================================================================================================
# Training data
# ======================================================================================================================


class GpuSource:
    """D0: the training rows copied once to the GPU as float16, a fresh permutation and one D4 index per sample each
    epoch from `rng` (the replication's data path, `landslide.train`)."""

    def __init__(self, ps: PatchSet, batch: int, rng: np.random.Generator, device: torch.device):
        arr = np.load(ps.data, mmap_mode="r") if isinstance(ps.data, Path) else ps.data
        self.x = rows_to_device(arr, ps.rows, device)
        self.y = torch.from_numpy(ps.labels).to(device)
        self.batch, self.rng, self.device = int(batch), rng, device
        self.n = len(ps.rows)
        self.wait_s = 0.0

    def epoch(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        perm = self.rng.permutation(self.n)
        ks = self.rng.integers(0, d4.N_TRANSFORMS, size=self.n)
        perm_t = torch.from_numpy(perm).to(self.device)
        ks_t = torch.from_numpy(ks).to(self.device)
        for s in range(self.n // self.batch):
            sl = slice(s * self.batch, (s + 1) * self.batch)
            idx = perm_t[sl]
            yield self.x[idx], ks_t[sl], self.y[idx]

    def release(self) -> None:
        del self.x, self.y


class StreamSource:
    """D1: batches streamed from the memmap (`landslide.improve.stream`), cropped on the GPU (`crops.t_crop`).

    Each epoch draws its rows (each training row once, or `n` stratum_sqrt draws with repeats) and their read-local
    order from the `order` stream, one D4 index per sample from `d4` and, with translation, one (dy, dx) per sample
    from `shift`. The crop starts at the centre offset plus the shift; detr is re-planed over it.
    """

    def __init__(self, ps: PatchSet, batch: int, px: int, k_detr: int, recipe: Mapping[str, Any],
                 icfg: Mapping[str, Any], seed: int, device: torch.device):
        if not isinstance(ps.data, Path):
            raise TypeError("D1 streams from a .npy file; pass its path")
        self.path, self.rows = ps.data, np.asarray(ps.rows, dtype=np.int64)
        self.batch, self.px, self.k, self.device = int(batch), int(px), int(k_detr), device
        self.chunk, self.buffer, self.prefetch = loader_params(icfg)
        self.translate = int(recipe["translate_px"])
        self.centre = (ps.stored_px - self.px) // 2
        self.n = len(self.rows)
        self.y_all = torch.from_numpy(ps.meta["label"].to_numpy().astype(np.float32)).to(device)
        self.probs = (stratum_sqrt_probs(self.rows, ps.meta["stratum"].to_numpy())
                      if recipe["sampling"] == "stratum_sqrt" else None)
        self.rng_order = stream_rng(icfg, seed, "order")
        self.rng_d4 = stream_rng(icfg, seed, "d4")
        self.rng_shift = stream_rng(icfg, seed, "shift")
        self.wait_s = 0.0
        self.chunks_read = 0

    def draw(self) -> np.ndarray:
        """The epoch's rows in read-local random order (one epoch's draws from the order stream)."""
        rows = self.rows if self.probs is None else self.rng_order.choice(self.rows, size=self.n, replace=True,
                                                                          p=self.probs)
        return epoch_sequence(rows, self.chunk, self.buffer, self.rng_order)

    def epoch(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        bm = batches(self.draw(), self.batch)
        ks_t = torch.from_numpy(self.rng_d4.integers(0, d4.N_TRANSFORMS, size=bm.size)).to(self.device)
        sh_t = None
        if self.translate:
            sh = self.rng_shift.integers(-self.translate, self.translate + 1, size=(bm.size, 2))
            sh_t = torch.from_numpy(self.centre + sh).to(self.device)
        reader = PrefetchReader(self.path, bm, self.chunk, self.prefetch)
        try:
            it = iter(reader)
            for s in range(len(bm)):
                t0 = time.perf_counter()
                rows, x = next(it)
                self.wait_s += time.perf_counter() - t0
                xg = torch.from_numpy(x).to(self.device)
                sl = slice(s * self.batch, (s + 1) * self.batch)
                if sh_t is None:
                    xc = C.t_crop(xg, self.centre, self.centre, self.px, self.k, torch.float16)
                else:
                    xc = C.t_crop(xg, sh_t[sl, 0], sh_t[sl, 1], self.px, self.k, torch.float16)
                yield xc, ks_t[sl], self.y_all[torch.from_numpy(rows).to(self.device)]
        finally:
            reader.close()
            self.chunks_read += reader.chunks_read

    def release(self) -> None:
        del self.y_all


def stream_norm_stats(ps: PatchSet, px: int, k_detr: int, device: torch.device,
                      chunk: int = C.LOAD_CHUNK) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std (ddof 0) of the centre crops of a stored dataset's rows, as float16 like the model
    sees them, in float64; chunks combined exactly (Chan et al.), rows read in ascending order."""
    arr = np.load(ps.data, mmap_mode="r") if isinstance(ps.data, Path) else ps.data
    rows = np.sort(np.asarray(ps.rows, dtype=np.int64))
    off = (int(arr.shape[-1]) - px) // 2
    n, mean, m2 = 0, None, None
    for i in range(0, len(rows), chunk):
        x = torch.from_numpy(np.ascontiguousarray(arr[rows[i:i + chunk]], dtype=np.float16)).to(device)
        xd = C.t_crop(x, off, off, px, k_detr, torch.float16).double()
        nb = xd.shape[0] * xd.shape[2] * xd.shape[3]
        mb = xd.mean(dim=(0, 2, 3))
        m2b = (xd - mb.reshape(1, -1, 1, 1)).square().sum(dim=(0, 2, 3))
        if mean is None:
            n, mean, m2 = nb, mb, m2b
        else:
            tot = n + nb
            delta = mb - mean
            mean = mean + delta * (nb / tot)
            m2 = m2 + m2b + delta.square() * (n * nb / tot)
            n = tot
    if mean is None:
        raise ValueError("no rows for the normalisation statistics")
    return mean.cpu().numpy(), torch.sqrt(m2 / n).cpu().numpy()


def _rows_sha(rows: np.ndarray) -> str:
    return hashlib.sha256(np.sort(np.asarray(rows, dtype=np.int64)).tobytes()).hexdigest()


def cached_norm(ps: PatchSet, px: int, k_detr: int, device: torch.device,
                cache_dir: Path | None) -> tuple[np.ndarray, np.ndarray, bool]:
    """`stream_norm_stats`, kept in `cache_dir` per (dataset, training rows, crop): every configuration of a run
    trains on the same rows, so they share the statistics. Returns (mean, std, from_cache)."""
    key = {"dataset": ps.name, "rows_sha256": _rows_sha(ps.rows), "n": int(len(ps.rows)), "px": int(px),
           "stored_px": int(ps.stored_px)}
    path = None
    if cache_dir is not None:
        path = Path(cache_dir) / f"{ps.name}_{key['rows_sha256'][:16]}_{px}.json"
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            if {k: d.get(k) for k in key} == key:
                return np.asarray(d["mean"], dtype=np.float64), np.asarray(d["std"], dtype=np.float64), True
    mean, std = stream_norm_stats(ps, px, k_detr, device)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(path, {**key, "mean": mean.tolist(), "std": std.tolist(), "dtype": "float64", "ddof": 0,
                           "rows": "centre crops (float16) of the training rows"})
    return mean, std, False


# ======================================================================================================================
# Evaluation
# ======================================================================================================================


@dataclass
class EvalSet:
    x: torch.Tensor
    y: np.ndarray
    kind: np.ndarray
    ids: np.ndarray


def load_eval_set(ps: PatchSet, px: int, k_detr: int, device: torch.device) -> EvalSet:
    """The rows' centre crops on the device (D0 rows unchanged), with labels, kinds and ids."""
    return EvalSet(C.load_crops(ps.data, ps.rows, px, k_detr, device), ps.labels, ps.kinds, ps.ids)


def inner_metrics(logits: torch.Tensor, y: np.ndarray, kind: np.ndarray) -> dict[str, float]:
    """From the (8, N) view logits: val_loss (mean BCE over the views), val_auc (all rows: the early-stopping metric),
    matched_pair_auc, background_auc and their mean, the selection score (`evaluation.inner_metrics`)."""
    yv = torch.from_numpy(np.asarray(y, dtype=np.float64)).expand(logits.shape[0], -1)
    loss = float(F.binary_cross_entropy_with_logits(logits.double(), yv))
    p = probs_from_logits(logits).numpy()
    pos = kind == POSITIVE
    mp = pos | (kind == MATCHED)
    bg = pos | (kind == BACKGROUND)
    matched = _auc(y[mp], p[mp]) if (kind == MATCHED).any() else math.nan
    background = _auc(y[bg], p[bg]) if (kind == BACKGROUND).any() else math.nan
    return {"val_loss": loss, "val_auc": _auc(y, p), "matched_pair_auc": matched, "background_auc": background,
            "selection_score": (matched + background) / 2}


class _Window:
    """Per-step training losses, logits and labels since the window opened (kept on the device)."""

    def __init__(self) -> None:
        self.loss: list[torch.Tensor] = []
        self.logit: list[torch.Tensor] = []
        self.y: list[torch.Tensor] = []

    def add(self, loss: torch.Tensor, logit: torch.Tensor, y: torch.Tensor) -> None:
        self.loss.append(loss)
        self.logit.append(logit)
        self.y.append(y)

    def summary(self) -> tuple[float, float]:
        """(mean batch loss in float64, ROC AUC of the logits), as `landslide.train` computes them per epoch."""
        loss = float(torch.stack(self.loss).double().mean())
        auc = _auc(torch.cat(self.y).cpu().numpy(), torch.cat(self.logit).cpu().numpy())
        return loss, auc


# ======================================================================================================================
# Training
# ======================================================================================================================


def train_unit(spec: UnitSpec, icfg: Mapping[str, Any], base: Mapping[str, Any], out_dir: Path, *,
               weights_path: Path | str | None = None, paths: Paths | None = None,
               device: str | torch.device | None = None, should_stop: Callable[[], bool] | None = None,
               check_limit: int | None = None, norm_cache: Path | None = None, overwrite: bool = False,
               show_progress: bool = True) -> dict[str, Any]:
    """Train `spec` and write `out_dir` (module docstring). Returns `done.json` plus `status` ("done" or
    "interrupted"); an exception writes `failed.json` and is re-raised; an existing `done.json` raises
    FileExistsError unless `overwrite`.

    `weights_path` defaults to torchvision's cached ImageNet file of the recipe's arch under `paths.torch_home`.
    `should_stop()` is asked before the first step and after every check that does not end the unit.
    `check_limit` ends the unit after that many checks without changing the schedule (smoke tests).
    `norm_cache` keeps D1's normalisation statistics per run (`cached_norm`).
    """
    out_dir = Path(out_dir)
    if (out_dir / "done.json").exists() and not overwrite:
        raise FileExistsError(f"{out_dir / 'done.json'} exists; pass overwrite=True to retrain")
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in out_dir.iterdir():
        if p.name in OUTPUT_FILES or p.name.startswith("preds_"):
            p.unlink()
    t0 = time.perf_counter()
    try:
        return _train(spec, icfg, base, out_dir, t0, weights_path=weights_path, paths=paths or Paths(),
                      device=device, should_stop=should_stop, check_limit=check_limit, norm_cache=norm_cache,
                      show_progress=show_progress)
    except Exception as e:
        commit, dirty = _git_state()
        _write_json(out_dir / "failed.json", {
            "unit": spec.unit, "configuration": spec.configuration, "run": spec.run, "seed": spec.seed,
            "improve_config_hash": improve_hash(dict(icfg)), "git_commit": commit, "git_dirty": dirty,
            "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(),
            "seconds": round(time.perf_counter() - t0, 2), "time": _now()})
        log.error("%s failed: %s: %s", spec.unit, type(e).__name__, e)
        raise
    finally:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()


def _train(spec: UnitSpec, icfg: Mapping[str, Any], base: Mapping[str, Any], out_dir: Path, t0: float, *,
           weights_path, paths: Paths, device, should_stop, check_limit, norm_cache,
           show_progress: bool) -> dict[str, Any]:
    _check_train_cfg(dict(base))
    if int(icfg["evaluation"]["tta_views"]) != d4.N_TRANSFORMS:
        raise ValueError("evaluation.tta_views: only the 8 D4 views are implemented")
    recipe, unit, seed = spec.recipe, spec.unit, spec.seed
    px, names = int(base["patch"]["px"]), list(base["channels"])
    k_detr = C.detr_index(names)
    check_recipe(recipe, icfg, spec.train.stored_px, px)
    if spec.val.stored_px < px:
        raise ValueError("evaluation rows are smaller than the crop")
    batch = int(recipe["batch_size"])
    if len(spec.train) < batch:
        raise ValueError(f"{unit}: {len(spec.train)} training rows is less than one batch of {batch}")
    steps = step_plan(recipe, float(icfg["evaluation"]["log_every_epochs"]), len(spec.train) // batch)
    if check_limit is not None and int(check_limit) < 1:
        raise ValueError("check_limit must be >= 1")
    schedule = LRSchedule(float(recipe["lr"]), steps.warmup, steps.total)
    noise_std = float(recipe["noise_std"])
    dev = _resolve_device(device)
    ihash, bhash = improve_hash(dict(icfg)), config_hash(dict(base))
    weights = (Path(weights_path) if weights_path is not None
               else M.weights_path(base, icfg, str(recipe["arch"]), paths))
    log.info("%s: %s on %s; %d train, %d eval rows; %d steps/epoch, %d checks, %d logging points; device %s", unit,
             spec.configuration, recipe["dataset"], len(spec.train), len(spec.val), steps.steps_per_epoch,
             len(steps.checks), len(steps.logs), dev)
    timing = {"load_s": 0.0, "norm_s": 0.0, "train_s": 0.0, "eval_s": 0.0, "predict_s": 0.0}

    with deterministic_mode():  # sets CUBLAS_WORKSPACE_CONFIG if CUDA has not started yet, so it comes first
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        seed_everything(seed)
        tl = time.perf_counter()
        if recipe["dataset"] == "D0":
            source: GpuSource | StreamSource = GpuSource(spec.train, batch, np.random.default_rng(seed), dev)
        else:
            source = StreamSource(spec.train, batch, px, k_detr, recipe, icfg, seed, dev)
        ev = load_eval_set(spec.val, px, k_detr, dev)
        timing["load_s"] = time.perf_counter() - tl

        tn = time.perf_counter()
        norm_from_cache = False
        if isinstance(source, GpuSource):
            mean, std = norm_stats(source.x)
        else:
            mean, std, norm_from_cache = cached_norm(spec.train, px, k_detr, dev, norm_cache)
        norm = Normaliser(mean, std)
        timing["norm_s"] = time.perf_counter() - tn
        _write_json(out_dir / "norm.json", {
            "channels": names, **norm.to_dict(), "dtype": "float64", "ddof": 0,
            "rows": f"training rows of the unit ({spec.train.name}; inner-val excluded), as the model sees them",
            "n_patches": len(spec.train), "unit": unit, "improve_config_hash": ihash, "config_hash": bhash,
            "from_cache": norm_from_cache})

        model = M.build(base, icfg, str(recipe["arch"]), weights, float(recipe["head_dropout"])).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=schedule(0), weight_decay=float(recipe["weight_decay"]))
        noise_gen = noise_generator(icfg, seed, dev) if noise_std > 0 else None
        stopper = EarlyStopping(int(recipe["patience_checks"]))
        check_of = {s: j for j, s in enumerate(steps.checks, start=1)}
        log_points = set(steps.logs)
        best_state: dict[str, torch.Tensor] | None = None
        best: dict[str, Any] = {}
        history: list[dict[str, Any]] = []
        logrows: list[dict[str, Any]] = []
        win_check, win_log = _Window(), _Window()
        step, stop_reason = 0, None
        t_check = t_mark = time.perf_counter()
        n_evals = 0

        def interrupted(checks_done: int) -> dict[str, Any]:
            info = {"unit": unit, "configuration": spec.configuration, "run": spec.run, "seed": seed,
                    "improve_config_hash": ihash, "checks_completed": checks_done, "steps_completed": step,
                    "reason": "should_stop callback", "seconds": round(time.perf_counter() - t0, 2), "time": _now()}
            _write_json(out_dir / "interrupted.json", info)
            log.warning("%s interrupted after %d check(s)", unit, checks_done)
            return {"status": "interrupted", **info}

        if should_stop is not None and should_stop():
            return interrupted(0)

        bar = progress(total=steps.total, desc=unit, unit="step", disable=not show_progress)
        lr = math.nan
        for _epoch in range(1, int(recipe["max_epochs"]) + 1):
            model.train()
            it = source.epoch()
            try:
                for xb16, ks, yb in it:
                    lr = schedule(step)
                    for g in opt.param_groups:
                        g["lr"] = lr
                    xb = norm.apply(d4.t_apply_per_sample(xb16, ks))
                    if noise_gen is not None:
                        xb = xb + noise_std * torch.randn(xb.shape, generator=noise_gen, device=dev, dtype=xb.dtype)
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
                        logits = model(xb)[:, 0]
                    loss = F.binary_cross_entropy_with_logits(logits.float(), yb)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    ld, lg = loss.detach(), logits.detach().float()
                    win_check.add(ld, lg, yb)
                    win_log.add(ld, lg, yb)
                    step += 1
                    bar.update(1)
                    if step not in log_points:
                        continue

                    # ---- logging point: evaluate in eval mode (no random draws), then back to training ----
                    te = time.perf_counter()
                    train_s = te - t_mark
                    train_loss, train_auc = win_log.summary()
                    if not math.isfinite(train_loss):
                        raise FloatingPointError(f"{unit}: non-finite training loss before step {step}")
                    logits_v = tta_logits(model, ev.x, batch_size=batch, norm=norm)
                    met = inner_metrics(logits_v, ev.y, ev.kind)
                    eval_s = time.perf_counter() - te
                    timing["train_s"] += train_s
                    timing["eval_s"] += eval_s
                    n_evals += 1
                    j = check_of.get(step)
                    logrows.append({"step": step, "epoch": steps.epoch_of(step), "check": j or 0, "lr": lr,
                                    "train_loss": train_loss, "train_auc": train_auc, **met,
                                    "train_seconds": round(train_s, 3), "eval_seconds": round(eval_s, 3)})
                    _write_csv(out_dir / "inner_log.csv", pd.DataFrame(logrows, columns=list(LOG_COLUMNS)))
                    win_log = _Window()
                    if j is not None:
                        c_loss, c_auc = win_check.summary()
                        win_check = _Window()
                        if stopper.update(j, met["val_auc"]):
                            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
                            best = {"check": j, "step": step, "epoch": j * float(recipe["check_every_epochs"]),
                                    **met}
                        history.append({"check": j, "step": step, "epoch": j * float(recipe["check_every_epochs"]),
                                        "lr": lr, "train_loss": c_loss, "train_auc": c_auc, **met,
                                        "seconds": round(time.perf_counter() - t_check, 3)})
                        t_check = time.perf_counter()
                        _write_csv(out_dir / "history.csv", pd.DataFrame(history, columns=list(HISTORY_COLUMNS)))
                        log.info("%s check %d (epoch %.2f) lr %.3g train_loss %.4f val_auc %.4f matched %.4f "
                                 "background %.4f%s", unit, j, history[-1]["epoch"], lr, c_loss, met["val_auc"],
                                 met["matched_pair_auc"], met["background_auc"],
                                 " (best)" if stopper.best_epoch == j else "")
                        if stopper.should_stop:
                            stop_reason = "early_stopping"
                        elif step == steps.total:
                            stop_reason = "max_epochs"
                        elif check_limit is not None and j >= int(check_limit):
                            stop_reason = "check_limit"
                        if stop_reason:
                            break
                        if should_stop is not None and should_stop():
                            bar.close()
                            return interrupted(j)
                    t_mark = time.perf_counter()
            finally:
                it.close()
            if stop_reason:
                break
        bar.close()

        if best_state is None:
            raise RuntimeError(f"{unit}: no check gave a finite early-stopping metric")
        model.load_state_dict(best_state)
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "unit": unit, "configuration": spec.configuration, "run": spec.run, "seed": seed,
                    "check": best["check"], "step": best["step"], "epoch": best["epoch"],
                    "val_auc": best["val_auc"], "matched_pair_auc": best["matched_pair_auc"],
                    "background_auc": best["background_auc"], "selection_score": best["selection_score"],
                    "improve_config_hash": ihash, "config_hash": bhash, "recipe": dict(recipe),
                    "arch": str(recipe["arch"]), "in_channels": len(names),
                    "head_dropout": float(recipe["head_dropout"])}, out_dir / "best.pt")

        tp = time.perf_counter()
        p_val = tta_predict(model, ev.x, batch_size=batch, norm=norm).numpy()
        _write_csv(out_dir / "preds_val.csv", pd.DataFrame({"id": ev.ids, "prob": p_val}))
        val_auc_check = _auc(ev.y, p_val)
        if val_auc_check != best["val_auc"]:
            log.warning("%s: early-stopping metric of the restored weights %.6f != the kept check's %.6f", unit,
                        val_auc_check, best["val_auc"])
        data_wait_s = source.wait_s
        source.release()
        del source, opt, ev
        n_test = _predict_tests(model, spec, norm, out_dir, px, k_detr, dev, batch, show_progress)
        timing["predict_s"] = time.perf_counter() - tp

    commit, dirty = _git_state()
    peak = torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else None
    peak_reserved = torch.cuda.max_memory_reserved(dev) / 2**30 if dev.type == "cuda" else None
    train_rows = step * batch
    done = {
        "unit": unit, "configuration": spec.configuration, "run": spec.run, "seed": seed, "protocol": spec.protocol,
        "recipe": dict(recipe), "improve_config_hash": ihash, "config_hash": bhash, "git_commit": commit,
        "git_dirty": dirty, "best_check": best["check"], "best_step": best["step"], "best_epoch": best["epoch"],
        "best_val_auc": best["val_auc"], "best_matched_pair_auc": best["matched_pair_auc"],
        "best_background_auc": best["background_auc"], "best_selection_score": best["selection_score"],
        "val_auc_recomputed": val_auc_check, "n_train": len(spec.train), "n_val": len(spec.val), "n_test": n_test,
        "train_dataset": spec.train.name, "val_dataset": spec.val.name, "steps_per_epoch": steps.steps_per_epoch,
        "steps_run": step, "checks_run": len(history), "evaluations": n_evals, "stop_reason": stop_reason,
        "batch_size": batch, "seconds": round(time.perf_counter() - t0, 2),
        **{k: round(v, 2) for k, v in timing.items()}, "data_wait_s": round(data_wait_s, 2),
        "train_rows_per_s": round(train_rows / timing["train_s"], 1) if timing["train_s"] > 0 else None,
        "eval_images_per_s": (round(n_evals * len(spec.val) * d4.N_TRANSFORMS / timing["eval_s"], 1)
                              if timing["eval_s"] > 0 else None),
        "peak_gpu_mem_gb": None if peak is None else round(peak, 3),
        "peak_gpu_reserved_gb": None if peak_reserved is None else round(peak_reserved, 3),
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev), "torch": torch.__version__,
        "finished": _now(),
    }
    _write_json(out_dir / "done.json", done)
    log.info("%s done: best check %d (epoch %.2f), val_auc %.4f, selection %.4f, %.1f s, peak GPU %s GiB", unit,
             best["check"], best["epoch"], best["val_auc"], best["selection_score"], done["seconds"],
             done["peak_gpu_mem_gb"])
    return {"status": "done", **done}


def _predict_tests(model: torch.nn.Module, spec: UnitSpec, norm: Normaliser, out_dir: Path, px: int, k_detr: int,
                   dev: torch.device, batch: int, show_progress: bool) -> dict[str, int]:
    """`preds_<name>.csv` (id, prob: 8-view TTA of the centre crops) for each test set of `spec`. No metric."""
    n_test = {}
    for name, ps in spec.tests.items():
        x = C.load_crops(ps.data, ps.rows, px, k_detr, dev)
        p = tta_predict(model, x, batch_size=batch, norm=norm, progress_desc=name if show_progress else None).numpy()
        del x
        _write_csv(out_dir / f"preds_{name}.csv", pd.DataFrame({"id": ps.ids, "prob": p}))
        n_test[name] = len(ps)
    return n_test


def add_test_predictions(spec: UnitSpec, icfg: Mapping[str, Any], base: Mapping[str, Any], out_dir: Path, *,
                         device: str | torch.device | None = None, show_progress: bool = True) -> dict[str, Any]:
    """Write a finished unit's missing test predictions from its kept weights (`best.pt`, `norm.json`).

    `train_unit` predicts the test sets from the kept weights after training, so this writes what it would have
    written had it been given them (I-06): for a unit that a night needing outer-test predictions finds finished
    without them (trained earlier, e.g. by another night). `done.json` is never changed; `tests_added.json` records
    the addition. Refuses a unit of another improve config, or one whose rows differ from `spec`'s. Returns the
    record.
    """
    out_dir = Path(out_dir)
    done = json.loads((out_dir / "done.json").read_text(encoding="utf-8"))
    ihash = improve_hash(dict(icfg))
    bad = [f"{k} {done.get(k)!r} != {v!r}" for k, v in (("improve_config_hash", ihash), ("unit", spec.unit),
                                                       ("n_train", len(spec.train)), ("n_val", len(spec.val)))
           if done.get(k) != v]
    if bad:
        raise ValueError(f"{out_dir.name}: done.json does not describe this unit ({'; '.join(bad)})")
    if not spec.tests:
        raise ValueError(f"{spec.unit}: no test sets to predict")
    t0 = time.perf_counter()
    px, names = int(base["patch"]["px"]), list(base["channels"])
    dev = _resolve_device(device)
    with deterministic_mode():
        model, info = M.load(out_dir / "best.pt", base, icfg, map_location=dev)
        if info.get("improve_config_hash") != ihash:
            raise ValueError(f"{out_dir / 'best.pt'} was trained under improve config "
                             f"{str(info.get('improve_config_hash'))[:12]}, not {ihash[:12]}")
        norm = Normaliser.from_json(out_dir / "norm.json")
        n_test = _predict_tests(model, spec, norm, out_dir, px, C.detr_index(names), dev,
                                int(spec.recipe["batch_size"]), show_progress)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    commit, dirty = _git_state()
    rec = {"unit": spec.unit, "improve_config_hash": ihash, "n_test": n_test, "from": "best.pt and norm.json",
           "git_commit": commit, "git_dirty": dirty, "seconds": round(time.perf_counter() - t0, 2), "time": _now()}
    _write_json(out_dir / "tests_added.json", rec)
    log.info("%s: test predictions added from the kept weights (%s rows) in %.1f s", spec.unit,
             ", ".join(f"{k} {v}" for k, v in n_test.items()), rec["seconds"])
    return rec
