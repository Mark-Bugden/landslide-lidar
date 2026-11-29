"""File locations of the improvement phase (`configs/improve.json` `paths`).

Inputs (the splits, dataset D1) live in `data/improve/`. Run outputs (runs, stage-2 scores, results, figures, logs)
go to `data/improve/smoke/` in smoke mode, so a smoke test never writes to the tracked `results/improve/`. The
replication's own locations come from `landslide.paths.Paths`, whose environment overrides (`LANDSLIDE_DATA_DIR`)
apply here too.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from landslide.paths import Paths


@dataclass(frozen=True)
class ImprovePaths:
    """Resolved locations. `ImprovePaths(smoke=True)` redirects run outputs to `data/improve/smoke/`."""

    smoke: bool = False
    base: Paths = field(default_factory=Paths)

    # ---- inputs (never redirected) ----
    @property
    def data(self) -> Path:
        return self.base.data / "improve"

    @property
    def splits_json(self) -> Path:
        return self.data / "splits.json"

    @property
    def d1(self) -> Path:
        return self.data / "D1"

    # ---- outputs (redirected in smoke mode) ----
    @property
    def out_root(self) -> Path:
        return self.data / "smoke" if self.smoke else self.data

    @property
    def runs(self) -> Path:
        return self.out_root / "runs"

    @property
    def stage2(self) -> Path:
        return self.out_root / "stage2"

    @property
    def results(self) -> Path:
        return self.out_root / "results" if self.smoke else self.base.root / "results" / "improve"

    @property
    def figures(self) -> Path:
        return self.out_root / "figures" if self.smoke else self.base.root / "figures" / "improve"

    @property
    def logs(self) -> Path:
        return self.out_root / "logs" if self.smoke else self.base.root / "logs" / "improve"
