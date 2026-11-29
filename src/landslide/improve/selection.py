"""The improvement ranking rule (`configs/improve.json` `selection`), fixed before any improvement training.

Pure functions, no I/O: the per-configuration means over (outer fold, seed) units, the M1 guard on inner
matched-pair AUC, the rank rule with its tie margin (ties go to fewer change groups, then list order), the shortlist
after Night 1 and the final choice after Night 2. Inputs are inner-validation values only (rule 3, GI-3).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from landslide.improve.config import configuration_names, n_changes


def unit_means(values: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """`values[configuration][unit]` -> the mean over units. Every configuration must have the same units."""
    units: set[str] | None = None
    for c, d in values.items():
        u = set(d)
        if not u:
            raise ValueError(f"configuration {c!r} has no units")
        if units is None:
            units = u
        elif u != units:
            raise ValueError(f"configuration {c!r} has units {sorted(u)}, others {sorted(units)}")
    return {c: float(np.mean([float(d[u]) for u in sorted(d)])) for c, d in values.items()}


def guard_eligible(matched: Mapping[str, float], cfg: dict[str, Any]) -> set[str]:
    """The configurations whose mean matched-pair AUC is >= the reference's minus the tolerance (I-00 M1)."""
    g = cfg["selection"]["guard"]
    ref = g["reference"]
    if ref not in matched:
        raise KeyError(f"the guard's reference {ref!r} has no matched-pair AUC")
    floor = float(matched[ref]) - float(g["tolerance"])
    return {c for c, v in matched.items() if float(v) >= floor}


def rank(score: Mapping[str, float], candidates: Iterable[str], cfg: dict[str, Any]) -> list[str]:
    """The rank rule over `candidates`: repeatedly, among those within `tie_margin` of the highest remaining score,
    the one with the fewest change groups, then the earliest in the configurations list."""
    names = configuration_names(cfg)
    cand = set(candidates)
    unknown = cand - set(names)
    if unknown:
        raise KeyError(f"unknown configurations {sorted(unknown)}")
    margin = float(cfg["selection"]["tie_margin"])
    order = {c: i for i, c in enumerate(names)}
    changes = {c: n_changes(cfg, c) for c in cand}
    left = [c for c in names if c in cand]
    out: list[str] = []
    while left:
        best = max(float(score[c]) for c in left)
        tied = [c for c in left if float(score[c]) >= best - margin]
        pick = min(tied, key=lambda c: (changes[c], order[c]))
        out.append(pick)
        left.remove(pick)
    return out


def _means(score_units: Mapping[str, Mapping[str, float]],
           matched_units: Mapping[str, Mapping[str, float]]) -> tuple[dict[str, float], dict[str, float]]:
    if set(score_units) != set(matched_units):
        raise ValueError("selection scores and matched-pair AUCs cover different configurations")
    score, matched = unit_means(score_units), unit_means(matched_units)
    if set(next(iter(score_units.values()))) != set(next(iter(matched_units.values()))):
        raise ValueError("selection scores and matched-pair AUCs cover different units")
    return score, matched


def shortlist(score_units: Mapping[str, Mapping[str, float]], matched_units: Mapping[str, Mapping[str, float]],
              cfg: dict[str, Any]) -> dict[str, Any]:
    """After Night 1: R0 plus the first `shortlist_size` other eligible configurations by the rank rule (I-00 R2)."""
    score, matched = _means(score_units, matched_units)
    ref = cfg["selection"]["guard"]["reference"]
    eligible = guard_eligible(matched, cfg)
    ranked = rank(score, eligible - {ref}, cfg)
    size = int(cfg["selection"]["shortlist_size"])
    return {"shortlist": [ref, *ranked[:size]], "ranked": ranked,
            "excluded_by_guard": sorted(set(score) - eligible), "score": score, "matched_pair_auc": matched}


def choose_final(score_units: Mapping[str, Mapping[str, float]], matched_units: Mapping[str, Mapping[str, float]],
                 cfg: dict[str, Any]) -> dict[str, Any]:
    """After Night 2: the first eligible configuration by the rank rule, R0 included. R0 means no new model."""
    score, matched = _means(score_units, matched_units)
    eligible = guard_eligible(matched, cfg)
    ranked = rank(score, eligible, cfg)
    ref = cfg["selection"]["guard"]["reference"]
    return {"chosen": ranked[0], "new_model": ranked[0] != ref, "ranked": ranked,
            "excluded_by_guard": sorted(set(score) - eligible), "score": score, "matched_pair_auc": matched}
