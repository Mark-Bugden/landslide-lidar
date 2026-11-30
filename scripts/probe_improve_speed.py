"""I-06: training and evaluation speeds at full size, measured before the Night 1 freeze.

The smoke tests train on 5 % of D1's storage chunks and evaluate about 200 rows, so they time a training step but
not a full-size evaluation, the normalisation pass, or whether streaming a run's 13.7 GB of D1 is disk-bound. This
script trains three units of run `outer_0` on all their rows (no smoke subset), seed 0, with the night's code
(`landslide.improve.units.protocol_unit`, `landslide.improve.train.train_unit`), each stopped after a few
early-stopping checks (`check_limit`, which leaves the schedule unchanged):

- R0: 2 checks = 2 D0 epochs = 8 evaluations of the full inner-validation set (the quarter-epoch logging);
- S1: 4 checks = 1 D1 epoch, so every training chunk is read once (the OS cache cannot hold the run's 13.7 GB);
  it also computes the run's normalisation statistics (a full read of the training rows);
- B1: 2 checks = half a D1 epoch on ResNet-34 (the statistics come from the probe's cache, as in a night).

Everything goes under `data/improve/smoke/probe/` (units, normalisation cache, `probe_summary.json`) and the log
under `data/improve/smoke/logs/`. It prints each unit's `done.json` timings and the mean training and evaluation
seconds per logging point from `inner_log.csv`. The inner scores are not used for anything, and no outer-test row
is predicted. About 10 minutes on the RTX 3060; a GPU job, so Mark runs it.

    uv run python scripts/probe_improve_speed.py
    uv run python scripts/probe_improve_speed.py --units S1:4   # one unit only
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from landslide.paths import Paths
from landslide.runner import prepare_environment

DEFAULT_UNITS = ("R0:2", "S1:4", "B1:2")
FIELDS = ("seconds", "load_s", "norm_s", "train_s", "eval_s", "predict_s", "data_wait_s", "train_rows_per_s",
          "eval_images_per_s", "evaluations", "checks_run", "steps_run", "steps_per_epoch", "n_train", "n_val",
          "peak_gpu_mem_gb", "peak_gpu_reserved_gb")


def _unit_arg(s: str) -> tuple[str, int]:
    name, _, k = s.partition(":")
    if not name or not k.isdigit() or int(k) < 1:
        raise argparse.ArgumentTypeError(f"expected CONFIGURATION:CHECKS, e.g. S1:4, got {s!r}")
    return name, int(k)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--units", nargs="+", type=_unit_arg, default=[_unit_arg(u) for u in DEFAULT_UNITS],
                    metavar="CONFIGURATION:CHECKS", help=f"default: {' '.join(DEFAULT_UNITS)}")
    ap.add_argument("--run", default="outer_0", help="the protocol run (default outer_0)")
    args = ap.parse_args(argv)

    paths = Paths()
    prepare_environment(paths)  # CUBLAS_WORKSPACE_CONFIG and TORCH_HOME before torch loads

    import pandas as pd
    import torch

    from landslide.config import load_config
    from landslide.improve.config import improve_hash, load_improve_config
    from landslide.improve.paths import ImprovePaths
    from landslide.improve.train import train_unit
    from landslide.improve.units import protocol_unit
    from landslide.logs import get_logger, setup_logging

    ipaths = ImprovePaths(smoke=True, base=paths)
    out = ipaths.out_root / "probe"
    setup_logging(ipaths.logs / f"probe_{time.strftime('%Y%m%d_%H%M%S')}.log")
    log = get_logger("probe")
    if not torch.cuda.is_available():
        log.error("no CUDA device: the probe measures the RTX 3060")
        return 1
    base, icfg = load_config(), load_improve_config()
    splits = json.loads(ipaths.splits_json.read_text(encoding="utf-8"))
    d1 = (ipaths.d1 / "patches.npy", pd.read_csv(ipaths.d1 / "meta.csv"))
    d0 = (paths.patches_npy, pd.read_csv(paths.meta_csv))
    log.info("speed probe: %s on run %s, seed 0, into %s (device %s)",
             ", ".join(f"{c} ({k} checks)" for c, k in args.units), args.run, out, torch.cuda.get_device_name(0))

    summary: dict[str, object] = {"task": "I-06", "run": args.run, "seed": 0, "improve_config_hash":
                                  improve_hash(icfg), "units": {}}
    for configuration, checks in args.units:
        spec = protocol_unit(configuration, args.run, 0, icfg, ipaths=ipaths, splits=splits, d0=d0, d1=d1)
        res = train_unit(spec, icfg, base, out / spec.unit, paths=paths, check_limit=checks,
                         norm_cache=out / "norm", overwrite=True)
        il = pd.read_csv(out / spec.unit / "inner_log.csv")
        norm = json.loads((out / spec.unit / "norm.json").read_text(encoding="utf-8"))
        rec = {k: res.get(k) for k in FIELDS}
        rec.update(configuration=configuration, check_limit=checks, dataset=spec.recipe["dataset"],
                   arch=spec.recipe["arch"], norm_from_cache=norm.get("from_cache"),
                   logging_points=len(il), mean_train_s_per_log=round(float(il["train_seconds"].mean()), 2),
                   mean_eval_s_per_log=round(float(il["eval_seconds"].mean()), 2),
                   train_s_per_log=il["train_seconds"].round(2).tolist(),
                   eval_s_per_log=il["eval_seconds"].round(2).tolist())
        summary["units"][spec.unit] = rec
        (out / "probe_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    print("\nunit                 load_s norm_s train_s eval_s wait_s  rows/s  img/s  train/log eval/log  peak GiB")
    for name, r in summary["units"].items():
        print(f"{name:20s} {r['load_s']:6.1f} {r['norm_s']:6.1f} {r['train_s']:7.1f} {r['eval_s']:6.1f} "
              f"{r['data_wait_s']:6.1f} {r['train_rows_per_s']:7.0f} {r['eval_images_per_s']:6.0f} "
              f"{r['mean_train_s_per_log']:9.2f} {r['mean_eval_s_per_log']:8.2f} {r['peak_gpu_mem_gb']:9.2f}")
    print(f"\nwritten: {(out / 'probe_summary.json').relative_to(paths.root).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
