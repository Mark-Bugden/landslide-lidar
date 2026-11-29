"""An improvement night (task I-05): `landslide.improve.runner`.

    uv run python scripts/run_improve.py --night 1             # Night 1, screening (Mark)
    uv run python scripts/run_improve.py --night 2             # Night 2, confirmation (needs the committed shortlist)
    uv run python scripts/run_improve.py --night 3             # Night 3, final (needs the selection freeze and the
                                                               # final pre-registration, committed)
    uv run python scripts/run_improve.py --night 1 --smoke     # smoke test; writes only under data/improve/smoke/
    uv run python scripts/run_improve.py --night 1 --dry-run   # preflight checks only
    uv run python scripts/run_improve.py --night 2 --max-hours 4

Resume: run the same command again; finished units and scored sheets are kept. Progress: the newest
`logs/improve/night<n>_*.log`; summary: `results/improve/night<n>_summary.json` (smoke: `data/improve/smoke/`).
Exit codes: 0 finished or dry run passed, 2 preflight failed, 1 runner error, 130 Ctrl-C. Decisions:
`docs/decisions/I-05.md`.
"""

import sys


def _main() -> int:
    # landslide.improve.runner does not import torch; main() sets CUBLAS_WORKSPACE_CONFIG and TORCH_HOME first.
    from landslide.improve.runner import main

    return main(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(_main())
