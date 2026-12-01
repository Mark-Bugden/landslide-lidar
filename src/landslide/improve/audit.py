"""Audit of a finished night (task I-07; reused by I-08): before any decision rests on a night's units, check that
every planned unit finished under the frozen config and that its records agree with each other.

Per unit (`audit_unit`), in `<runs>/<configuration>_<run>_s<seed>/`:
- `done.json` exists, with no `failed.json` or `interrupted.json`; it names the unit, carries the improve config hash,
  a clean git tree, the protocol `improve` and a real stop (early stopping or the end of the schedule, never a smoke
  test's check limit); its inner metrics at the kept check are finite;
- `history.csv` has one row per check run; the kept check is the first with the highest early-stopping metric (the
  rule of `landslide.train.EarlyStopping`: only a strictly higher value replaces the best), and its row holds the
  metrics `done.json` reports;
- `best.pt` carries the same check, selection score and improve config hash;
- outer-test predictions (`preds_test.csv`) exist exactly when the night writes them (Night 2), never otherwise
  (GI-3);
- the night summary's record of the unit agrees with `done.json`.

`audit_night` adds the summary's own checks (the night finished under this config, nothing missing) and collects
the per-unit values the selection uses. Nothing here computes a metric: every value is read from the units' records,
and only inner-validation values are read (rule 3).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from landslide.improve.runner import NightPlan, unit_name

STOPS = ("early_stopping", "max_epochs")
#: done.json's inner metrics at the kept check, and their history.csv columns.
METRICS = {"best_val_auc": "val_auc", "best_matched_pair_auc": "matched_pair_auc",
           "best_background_auc": "background_auc", "best_selection_score": "selection_score"}
KEPT = ("best_check", "best_epoch", "checks_run", "stop_reason", "seconds", "git_commit")


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def audit_unit(d: Path, configuration: str, run: str, seed: int, ihash: str, with_test: bool,
               summary_rec: Mapping[str, Any] | None = None) -> tuple[list[str], dict[str, Any]]:
    """(problems, values) of one unit's directory; values are done.json's inner metrics and `KEPT` fields."""
    name = unit_name(configuration, run, seed)
    d = Path(d)
    if not (d / "done.json").is_file():
        return [f"{name}: no done.json"], {}
    done = json.loads((d / "done.json").read_text(encoding="utf-8"))
    problems = [f"{name}: {m} exists" for m in ("failed.json", "interrupted.json") if (d / m).exists()]
    for k, want in (("unit", name), ("configuration", configuration), ("run", run), ("seed", seed),
                    ("improve_config_hash", ihash), ("protocol", "improve"), ("git_dirty", False)):
        if done.get(k) != want:
            problems.append(f"{name}: done.json {k} is {done.get(k)!r}, expected {want!r}")
    if done.get("stop_reason") not in STOPS:
        problems.append(f"{name}: stop reason {done.get('stop_reason')!r} (expected one of {STOPS})")
    bad = [k for k in METRICS if not _finite(done.get(k))]
    if bad:
        problems.append(f"{name}: non-finite or missing {bad} in done.json")

    hist = pd.read_csv(d / "history.csv") if (d / "history.csv").is_file() else None
    if hist is None or len(hist) != done.get("checks_run"):
        problems.append(f"{name}: history.csv has {None if hist is None else len(hist)} rows, done.json "
                        f"{done.get('checks_run')} checks")
    elif not bad:
        kept = int(hist["check"].iloc[int(hist["val_auc"].to_numpy().argmax())])  # the first maximum
        if kept != done.get("best_check"):
            problems.append(f"{name}: the first check with the highest val_auc is {kept}, done.json keeps "
                            f"{done.get('best_check')}")
        row = hist.loc[hist["check"] == done.get("best_check")]
        if len(row) != 1:
            problems.append(f"{name}: history.csv has no single row for check {done.get('best_check')}")
        else:
            off = [k for k, col in METRICS.items() if float(row[col].iloc[0]) != float(done[k])]
            if off:
                problems.append(f"{name}: history.csv's kept row differs from done.json in {off}")

    if not (d / "best.pt").is_file():
        problems.append(f"{name}: no best.pt")
    else:
        import torch

        b = torch.load(d / "best.pt", map_location="cpu", weights_only=True)
        for k, want in (("check", done.get("best_check")), ("selection_score", done.get("best_selection_score")),
                        ("improve_config_hash", ihash), ("configuration", configuration)):
            if b.get(k) != want:
                problems.append(f"{name}: best.pt {k} is {b.get(k)!r}, expected {want!r}")

    has_test = (d / "preds_test.csv").exists()
    if with_test and not has_test:
        problems.append(f"{name}: outer-test predictions (preds_test.csv) are missing")
    if not with_test and has_test:
        problems.append(f"{name}: preds_test.csv exists, but this night writes no outer-test predictions (GI-3)")

    if summary_rec is not None:
        if summary_rec.get("status") not in ("done", "skipped") or "problem" in summary_rec:
            problems.append(f"{name}: the summary records status {summary_rec.get('status')!r}"
                            f"{', ' + summary_rec['problem'] if 'problem' in summary_rec else ''}")
        off = [k for k in METRICS if summary_rec.get(k) != done.get(k)]
        if off:
            problems.append(f"{name}: the summary's {off} differ from done.json")
    return problems, {**{k: done.get(k) for k in METRICS}, **{k: done.get(k) for k in KEPT}}


def audit_night(plan: NightPlan, runs_dir: Path, ihash: str,
                summary: Mapping[str, Any] | None) -> dict[str, Any]:
    """Every unit of `plan` (`audit_unit`) and the night summary. Returns {"problems", "units", "git_commits"}."""
    problems: list[str] = []
    if summary is None:
        problems.append(f"no night {plan.night} summary")
    else:
        for k, want in (("night", plan.night), ("smoke", plan.smoke), ("improve_config_hash", ihash),
                        ("status", "finished"), ("missing_units", []), ("missing_scores", []), ("git_dirty", False)):
            if summary.get(k) != want:
                problems.append(f"summary: {k} is {summary.get(k)!r}, expected {want!r}")
    recs = (summary or {}).get("units") or {}
    units: dict[str, dict[str, Any]] = {}
    for c, r, s in plan.units():
        name = unit_name(c, r, s)
        p, v = audit_unit(Path(runs_dir) / name, c, r, s, ihash, plan.with_test,
                          recs.get(name, {}) if summary is not None else None)
        if summary is not None and name not in recs:
            p.append(f"{name}: not in the summary")
        problems += p
        units[name] = {"configuration": c, "run": r, "seed": s, **v}
    commits = sorted({str(u.get("git_commit")) for u in units.values()})
    return {"problems": problems, "units": units, "git_commits": commits}


def selection_values(units: Mapping[str, Mapping[str, Any]], metric: str) -> dict[str, dict[str, float]]:
    """`{configuration: {"<run>_s<seed>": value}}` of one done.json metric, the input of
    `landslide.improve.selection` (whose unit keys must be the same for every configuration)."""
    out: dict[str, dict[str, float]] = {}
    for u in units.values():
        key = f"{u['run']}_s{u['seed']}"
        cfg = out.setdefault(str(u["configuration"]), {})
        if key in cfg:
            raise ValueError(f"two units of {u['configuration']} for {key}")
        cfg[key] = float(u[metric])
    return out
