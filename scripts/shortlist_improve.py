"""I-07: audit Night 1 and write the shortlist for Night 2 (`results/improve/shortlist.json`).

1. The improve config must equal its frozen hash (`configs/improve.sha256`).
2. `landslide.improve.audit.audit_night` checks every Night 1 unit in `data/improve/runs/` and the night summary
   (`results/improve/night1_summary.json`). Any problem stops the script before anything is written.
3. The shortlist rule, fixed in code before any improvement training (`landslide.improve.selection.shortlist`), is
   applied to each unit's inner-validation selection score and matched-pair AUC at its kept check, read from
   `done.json`: R0 plus the first `selection.shortlist_size` configurations by the rank rule among those that pass
   the M1 guard.

The output holds the shortlist (the only field Night 2 reads), the ranking, the guard, every configuration's means and
per-unit values, and the audit. No timestamps; a rerun on the same units writes the same bytes. CPU only, seconds.

    uv run python scripts/shortlist_improve.py
"""

from __future__ import annotations

import json
import sys

from landslide.config import frozen_hash
from landslide.improve import selection as SEL
from landslide.improve.audit import METRICS, audit_night, selection_values
from landslide.improve.config import (IMPROVE_SHA_PATH, changed_groups, configuration_names, improve_hash,
                                      load_improve_config)
from landslide.improve.paths import ImprovePaths
from landslide.improve.runner import night_plan
from landslide.logs import get_logger, setup_logging
from landslide.paths import Paths


def main(argv: list[str] | None = None) -> int:
    paths = Paths()
    ipaths = ImprovePaths(base=paths)
    setup_logging(ipaths.logs / "shortlist_improve.log")
    log = get_logger("shortlist")
    icfg = load_improve_config()
    ihash = improve_hash(icfg)
    if frozen_hash(IMPROVE_SHA_PATH) != ihash:
        log.error("configs/improve.json (hash %s) is not the frozen config (%s)", ihash[:12],
                  str(frozen_hash(IMPROVE_SHA_PATH))[:12])
        return 1
    plan = night_plan(icfg, 1, False, ipaths)
    sp = ipaths.results / "night1_summary.json"
    summary = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else None
    audit = audit_night(plan, ipaths.runs, ihash, summary)
    for p in audit["problems"]:
        log.error("audit: %s", p)
    if audit["problems"]:
        log.error("Night 1 did not pass the audit (%d problem(s)); no shortlist written", len(audit["problems"]))
        return 1
    log.info("audit passed: %d units of Night 1, config %s, commit(s) %s", len(audit["units"]), ihash[:12],
             ", ".join(c[:7] for c in audit["git_commits"]))

    units = audit["units"]
    score = selection_values(units, "best_selection_score")
    matched = selection_values(units, "best_matched_pair_auc")
    background = SEL.unit_means(selection_values(units, "best_background_auc"))
    res = SEL.shortlist(score, matched, icfg)
    sel = icfg["selection"]
    ref = sel["guard"]["reference"]
    floor = res["matched_pair_auc"][ref] - float(sel["guard"]["tolerance"])
    order = {c: i for i, c in enumerate(res["ranked"], start=1)}
    configs = {}
    for c in configuration_names(icfg):
        configs[c] = {
            "selection_score": res["score"][c], "matched_pair_auc": res["matched_pair_auc"][c],
            "background_auc": background[c], "passes_guard": c not in res["excluded_by_guard"],
            "rank": order.get(c), "changed_groups": changed_groups(icfg, c), "shortlisted": c in res["shortlist"],
            "units": {k: {m: units[k][m] for m in (*METRICS, "best_check", "best_epoch", "checks_run", "stop_reason")}
                      for k in sorted(units) if units[k]["configuration"] == c},
        }
    out = {
        "task": "I-07", "night": 1, "improve_config_hash": ihash, "night1_git_commits": audit["git_commits"],
        "shortlist": res["shortlist"],
        "ranked": res["ranked"], "excluded_by_guard": res["excluded_by_guard"],
        "guard": {"metric": sel["guard"]["metric"], "reference": ref, "tolerance": sel["guard"]["tolerance"],
                  "floor": floor},
        "rules": {k: sel[k] for k in ("unit_means", "rank_rule", "shortlist_rule", "tie_margin", "shortlist_size")},
        "values": "inner validation only, at each unit's kept check (done.json); means over outer_0 and outer_1, "
                  "seed 0",
        "configurations": configs,
        "audit": {"units": len(units), "problems": [], "checks": "landslide.improve.audit (I-07)"},
    }
    dest = ipaths.results / "shortlist.json"
    dest.write_bytes((json.dumps(out, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))  # "\n" on Windows too

    log.info("%-4s %-9s %-9s %-9s %-6s %-5s %s", "id", "score", "matched", "backgr.", "guard", "rank", "changes")
    for c, v in configs.items():
        log.info("%-4s %.5f   %.5f   %.5f   %-6s %-5s %d%s", c, v["selection_score"], v["matched_pair_auc"],
                 v["background_auc"], "ok" if v["passes_guard"] else "OUT", v["rank"] or "-", len(v["changed_groups"]),
                 "   shortlisted" if v["shortlisted"] else "")
    log.info("guard floor (R0's matched-pair AUC - %s): %.5f", sel["guard"]["tolerance"], floor)
    log.info("SHORTLIST for Night 2: %s; written %s", ", ".join(res["shortlist"]),
             dest.relative_to(paths.root).as_posix())
    return 0


if __name__ == "__main__":
    sys.exit(main())
