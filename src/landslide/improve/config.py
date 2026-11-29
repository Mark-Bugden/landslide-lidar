"""Load the improvement config, derive its hashes and random streams, and resolve the configurations.

The config hash uses the replication's rule (`landslide.config.config_hash`: canonical JSON without `status`). The
splits get a hash of their own block, so a later change elsewhere in the config (a dataset value, a runner limit)
doesn't make `data/improve/splits.json` stale.

A configuration is R0's recipe (`recipe_R0`) with the overrides of its chain of bases applied in order. Its number
of changes is the number of `change_groups` with at least one key that differs from R0; the tie rule prefers fewer.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from landslide.config import canonical_json, config_hash
from landslide.paths import REPO_ROOT

IMPROVE_CONFIG_PATH = REPO_ROOT / "configs" / "improve.json"
IMPROVE_SHA_PATH = REPO_ROOT / "configs" / "improve.sha256"


def load_improve_config(path: Path | str | None = None) -> dict[str, Any]:
    """Read the improvement config JSON. Defaults to `configs/improve.json`."""
    p = Path(path) if path is not None else IMPROVE_CONFIG_PATH
    with p.open(encoding="utf-8") as f:
        return json.load(f)


def improve_hash(cfg: dict[str, Any]) -> str:
    """The config hash, by the replication's rule (`status` left out)."""
    return config_hash(cfg)


def splits_hash(cfg: dict[str, Any]) -> str:
    """sha256 of the canonical JSON of the `splits` block alone."""
    return hashlib.sha256(canonical_json(cfg["splits"])).hexdigest()


def splits_rng(cfg: dict[str, Any], stream: str, *keys: int) -> np.random.Generator:
    """`default_rng(SeedSequence([splits.seed, stream id, *keys]))` for a stream registered in `splits.streams`."""
    sp = cfg["splits"]
    try:
        sid = int(sp["streams"][stream])
    except KeyError as e:
        raise KeyError(f"random stream {stream!r} is not registered in splits.streams") from e
    return np.random.default_rng(np.random.SeedSequence([int(sp["seed"]), sid, *(int(k) for k in keys)]))


# ======================================================================================================================
# Configurations
# ======================================================================================================================


def configuration_names(cfg: dict[str, Any]) -> list[str]:
    """The configurations in list order (the last tie-break of the rank rule)."""
    return [c["name"] for c in cfg["configurations"]]


def recipe_r0(cfg: dict[str, Any]) -> dict[str, Any]:
    """R0's recipe: `recipe_R0` without its note."""
    return {k: v for k, v in cfg["recipe_R0"].items() if k != "note"}


def resolve(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    """The full recipe of configuration `name`: R0's, then each base's overrides from the root down."""
    by = {c["name"]: c for c in cfg["configurations"]}
    if name not in by:
        raise KeyError(f"unknown configuration {name!r}")
    chain: list[dict[str, Any]] = []
    seen: set[str] = set()
    cur: str | None = name
    while cur is not None:
        if cur in seen:
            raise ValueError(f"configuration {name!r}: cycle in its bases")
        seen.add(cur)
        if cur not in by:
            raise KeyError(f"configuration {name!r}: unknown base {cur!r}")
        chain.append(by[cur])
        cur = by[cur]["base"]
    recipe = recipe_r0(cfg)
    for c in reversed(chain):
        unknown = set(c["overrides"]) - set(recipe)
        if unknown:
            raise KeyError(f"configuration {c['name']!r} overrides unknown keys {sorted(unknown)}")
        recipe.update(c["overrides"])
    return recipe


def changed_groups(cfg: dict[str, Any], name: str) -> list[str]:
    """The change groups in which configuration `name` differs from R0, in `change_groups` order."""
    r0, rec = recipe_r0(cfg), resolve(cfg, name)
    return [g for g, keys in cfg["change_groups"].items() if any(rec[k] != r0[k] for k in keys)]


def n_changes(cfg: dict[str, Any], name: str) -> int:
    return len(changed_groups(cfg, name))
