"""The regression check of I-03 (gate GI-1; `configs/improve.json` `regression`).

R0's recipe, trained by the improvement trainer on the replication's own rows of a unit (`units.replication_unit`),
must reproduce that replication unit bit for bit. `compare_runs(ref, new)` compares the two run directories:

- `history.csv`: every column the replication writes except `seconds`, as exact floats (the new trainer's checks
  fall at epoch ends, so check j is epoch j);
- `preds_val.csv`, `preds_test.csv`: the bytes;
- `norm.json`: mean and std;
- `best.pt`: every tensor of the state dict (`torch.equal`), the kept epoch and its AUC;
- `done.json`: best epoch and AUC, epochs run, stop reason, row counts.

The result is a dict of named checks (True/False, with detail) and `pass` = all of them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

HISTORY_COLUMNS = ("epoch", "lr", "train_loss", "train_auc", "val_loss", "val_auc")
STOP_REASONS = {"early_stopping": "early_stopping", "max_epochs": "max_epochs", "epoch_limit": "check_limit"}


def _json(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def compare_runs(ref: Path, new: Path) -> dict[str, Any]:
    ref, new = Path(ref), Path(new)
    checks: dict[str, dict[str, Any]] = {}

    def put(name: str, ok: bool, detail: str) -> None:
        checks[name] = {"ok": bool(ok), "detail": detail}

    h_ref, h_new = pd.read_csv(ref / "history.csv"), pd.read_csv(new / "history.csv")
    if len(h_ref) != len(h_new):
        put("history", False, f"{len(h_ref)} epochs in the reference, {len(h_new)} checks in the new run")
    else:
        bad = [c for c in HISTORY_COLUMNS
               if h_ref[c].to_numpy(dtype=np.float64).tolist() != h_new[c].to_numpy(dtype=np.float64).tolist()]
        put("history", not bad, f"{len(h_ref)} rows; columns {', '.join(HISTORY_COLUMNS)} "
            + ("identical" if not bad else f"differ: {bad}"))

    for f in ("preds_val.csv", "preds_test.csv"):
        a, b = (ref / f).read_bytes(), (new / f).read_bytes()
        put(f, a == b, f"{len(a)} bytes " + ("identical" if a == b else f"differ ({len(b)} bytes in the new run)"))

    n_ref, n_new = _json(ref / "norm.json"), _json(new / "norm.json")
    same = n_ref["mean"] == n_new["mean"] and n_ref["std"] == n_new["std"]
    put("norm.json", same, "mean and std " + ("identical" if same else "differ"))

    b_ref = torch.load(ref / "best.pt", map_location="cpu", weights_only=True)
    b_new = torch.load(new / "best.pt", map_location="cpu", weights_only=True)
    s_ref, s_new = b_ref["state_dict"], b_new["state_dict"]
    if s_ref.keys() != s_new.keys():
        put("best.pt", False, "state dict keys differ")
    else:
        diff = [k for k in s_ref if not torch.equal(s_ref[k], s_new[k])]
        meta_ok = (b_ref["epoch"], b_ref["val_auc"]) == (b_new["check"], b_new["val_auc"])
        put("best.pt", not diff and meta_ok,
            f"{len(s_ref)} tensors " + ("identical" if not diff else f"differ: {len(diff)} (first {diff[0]})")
            + f"; kept epoch {b_ref['epoch']} / check {b_new['check']}")

    d_ref, d_new = _json(ref / "done.json"), _json(new / "done.json")
    pairs = {"best epoch": (d_ref["best_epoch"], d_new["best_check"]),
             "best AUC": (d_ref["best_val_auc"], d_new["best_val_auc"]),
             "epochs run": (d_ref["epochs_run"], d_new["checks_run"]),
             "stop reason": (STOP_REASONS.get(d_ref["stop_reason"]), d_new["stop_reason"]),
             "rows": ((d_ref["n_train"], d_ref["n_val"], d_ref["n_test"]),
                      (d_new["n_train"], d_new["n_val"], sum(d_new["n_test"].values())))}
    bad = [k for k, (a, b) in pairs.items() if a != b]
    put("done.json", not bad, ("identical: " if not bad else f"differ in {bad}: ")
        + "; ".join(f"{k} {a}" for k, (a, _) in pairs.items()))
    return {"checks": checks, "pass": all(c["ok"] for c in checks.values())}
