"""I-03's regression test (gate GI-1): R0's recipe must reproduce a replication unit bit for bit.

The improvement trainer (`landslide.improve.train`) trains the replication's unit `regression.run` x
`regression.seed` (a_f0, seed 0) with R0's recipe, on D0 and the replication's own rows and inner validation
(`landslide.improve.units.replication_unit`), with quarter-epoch logging on, into `data/improve/regression/`. Then
`landslide.improve.regression.compare_runs` compares it with the replication's run directory (`data/runs/a_f0_s0/`,
read-only) and the result goes to `results/improve/regression_r0.json` (no timestamps or timings, so a passing rerun
of the same commit writes the same bytes).

A GPU training of about 2-3 minutes; the replication trained on the GPU, so the test needs CUDA.

    uv run python scripts/regress_r0.py                 # train, compare, write the result
    uv run python scripts/regress_r0.py --compare-only  # compare an existing regression run again
"""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before torch starts CUDA

from landslide.config import config_hash, load_config  # noqa: E402
from landslide.improve.config import improve_hash, load_improve_config  # noqa: E402
from landslide.improve.paths import ImprovePaths  # noqa: E402
from landslide.logs import get_logger, setup_logging  # noqa: E402
from landslide.paths import REPO_ROOT, Paths  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare-only", action="store_true", help="skip training; compare the existing run")
    args = ap.parse_args(argv)
    paths, ipaths = Paths(), ImprovePaths()
    os.environ["TORCH_HOME"] = str(paths.torch_home)
    setup_logging(ipaths.logs / "regress_r0.log")
    log = get_logger("regress_r0")
    base, icfg = load_config(), load_improve_config()
    reg = icfg["regression"]
    run, seed = str(reg["run"]), int(reg["seed"])
    ref = REPO_ROOT / reg["reference_dir"]
    out = ipaths.data / "regression" / f"{run}_s{seed}"
    if not (ref / "done.json").exists():
        log.error("the replication unit %s is missing", ref)
        return 1

    from landslide.improve.regression import compare_runs

    git_commit = None
    if not args.compare_only:
        import torch

        from landslide.improve.train import train_unit
        from landslide.improve.units import replication_unit

        if not torch.cuda.is_available():
            log.error("the replication trained on the GPU; the regression test needs CUDA")
            return 1
        spec = replication_unit(run, seed, icfg, paths=paths)
        log.info("regression unit %s: %d train, %d inner-val, %d test rows", spec.unit, len(spec.train),
                 len(spec.val), sum(len(t) for t in spec.tests.values()))
        res = train_unit(spec, icfg, base, out, paths=paths, overwrite=True)
        git_commit = res["git_commit"]
        log.info("trained in %.1f s (%d checks, %d logging evaluations)", res["seconds"], res["checks_run"],
                 res["evaluations"])
    done = json.loads((out / "done.json").read_text(encoding="utf-8"))
    cmp = compare_runs(ref, out)
    for name, c in cmp["checks"].items():
        log.info("%-15s %s  %s", name, "OK  " if c["ok"] else "FAIL", c["detail"])
    ref_done = json.loads((ref / "done.json").read_text(encoding="utf-8"))
    result = {
        "task": "I-03", "gate": "GI-1", "unit": f"{run}_s{seed}", "reference_dir": reg["reference_dir"],
        "reference_config_hash": ref_done["config_hash"], "reference_git_commit": ref_done["git_commit"],
        "config_hash": config_hash(base), "improve_config_hash": improve_hash(icfg),
        "git_commit": done["git_commit"] if git_commit is None else git_commit, "git_dirty": done["git_dirty"],
        "recipe": "R0", "quarter_epoch_logging": {"log_every_epochs": icfg["evaluation"]["log_every_epochs"],
                                                  "evaluations": done["evaluations"], "checks": done["checks_run"]},
        "device": done["device"], "torch": done["torch"], **cmp,
    }
    dest = paths.root / "results" / "improve" / "regression_r0.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    log.info("regression %s; %s written", "PASSED" if cmp["pass"] else "FAILED", dest.relative_to(paths.root))
    return 0 if cmp["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
