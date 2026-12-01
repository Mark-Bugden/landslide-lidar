# Plan: model improvement (phase 3b)

Written 2026-11-28 for an agent picking this up without the earlier conversation. Read this file in full, then
`REPLICATION.md`, `PREREGISTRATION.md` §7, `docs/PLAN.md` §3–§4 (rules and layout, which still apply) and
`docs/BRIEF.md` ("Data sources", "Constraints", "Claims"). Mark (Mark Bugden) owns the repo and reviews through pull
requests.

---

## 0. Where things stand

- **The spike's claims are verified** (`REPLICATION.md`, merged). The frozen recipe (ResNet-18, 300 m patches, 7
  channels, 3 seeds) gives:

  | Test | Ours | Threshold |
  | --- | --- | --- |
  | (a) held-out flysch sheets, ROC AUC | 0.800 [0.786, 0.816] | 0.75 |
  | (b) transfer to other kraje, ROC AUC | 0.758 [0.739, 0.777] | 0.65 |
  | Stage 2: whole reserved sheets, precision at 50 % object recall | 0.581 [0.393, 0.838] | 0.30 |

- **What the run showed about the model** (`REPLICATION.md` §7):
  - It learns almost everything that generalises within its first epoch (about 3,000 patches), then mostly memorises:
    training AUC passes 0.95 while validation levels off.
  - Its probabilities are overconfident: they rank well but aren't calibrated.
  - The recipe uses 3,566 positives; about 18,000 feasible positive points exist on 13,824 polygons.
- **The project goal** (Mark, 2026-11-27): a portfolio project, ideally with real-world use. The replication was a
  verification step; now the aim is the best model, evaluated honestly. The demo (phase 4, planned separately)
  will use the best verified model.

## 1. Goal and non-goals

**Goal.** A model that finds mapped landslides on whole map sheets better than the replication model, with an
honest estimate of how much better, ready for the demo.

**Non-goals.**
- Changing the replication record. `configs/landslide.json`, `configs/landslide.sha256`, `PREREGISTRATION.md`,
  `REPLICATION.md`, the replication's tracked results and `data/runs/` are read-only.
- New data sources. The eight inputs in `docs/BRIEF.md` stay the only data; anything else needs Mark.
- A different patch size or grid. The stage-2 lattice and the demo depend on 300 m windows on the 2 m grid.

## 2. Decisions (confirmed by Mark on 2026-11-29)

| # | Decision | Confirmed |
| --- | --- | --- |
| M1 | Target metric | Whole-sheet detection: precision at 50 % object recall (P@R50), the stage-2 metric. Guard, checked on inner validation at the shortlist and the final choice: a configuration's mean matched-pair ROC AUC must be at least R0's minus 0.005 on the same folds and seeds. |
| M2 | Compute budget | Three overnight runs (screening, confirmation, final), each capped at 8 h. A run that doesn't finish resumes the next night. |
| M3 | Architecture scope | ResNet-18 and ResNet-34 (both torchvision ImageNet weights). Nothing larger in this phase. |
| M4 | Final check | Once, on the 20 reserved stage-2 sheets, against the replication model, pre-registered before it runs. The demo uses the new model unless the check says "worse". |

Details, the reasons and two agent readings (R0's training rows, the shortlist) are in `docs/decisions/I-00.md`.

## 3. Rules (in addition to `docs/PLAN.md` §3)

1. **Separate everything.** New config `configs/improve.json`, data under `data/improve/`, tracked results under
   `results/improve/`, figures under `figures/improve/`, decision records `docs/decisions/I-<nn>.md`. New code goes in
   new modules, or behind config switches in existing ones. The replication code path must keep producing exactly
   what it produced (§5, I-03).
2. **The 20 reserved stage-2 sheets stay untouched** until the final check (Night 3): no training, tuning,
   threshold choice or inspection of any score on them. They stay excluded from every dataset, with the 150 m
   buffer, as now.
3. **No decision uses outer-test data** (§4). Outer-test predictions are written to disk, but nobody computes or
   looks at their metrics until the selection-freeze commit.
4. **Overnight runs are Mark's.** Agents build, test and smoke-test; Mark starts each night with one command. In
   between, no agent GPU job runs longer than a smoke test.
5. **Fixed before each night.** Configurations, seeds, the ranking rule and the shortlist rule are committed before
   the night that uses them, never changed after seeing its results.
6. **Honest reporting.** Report every configuration tried, including the ones that lose. Tag claims [V], [E], [I].
7. **Data rules stay** (`docs/BRIEF.md` "Constraints"): nothing derived from the surveyed sheets, the geology or
   the susceptibility map is ever committed or shown; no map-sheet outlines.
8. **WebSearch:** the brief's budget of 10 calls across all phases still applies (0 used so far). Log any call in
   `docs/websearch_log.md`.
9. **If the permission system denies an action,** stop and tell Mark. Don't work around it, and don't ask another
   agent to do it.

## 4. Evaluation protocol

- **Outer folds.** 5 spatial folds over all 751 stage-1 sheets, built from the existing 15 km blocks (all four
  strata), assigned greedily to balance eligible polygons, with a fixed seed recorded in `configs/improve.json`. Every
  sheet is outer-test exactly once.
- **Inner validation.** Within each outer fold's training blocks, carve inner-validation blocks by the replication's
  rule (≥ 15 % of the training eligible polygons, seeded), applied within each stratum (I-01). Early stopping and
  every selection decision use inner validation only.
- **As built (I-01):** `docs/IMPROVEMENT_PROTOCOL.md` is the one-page protocol; `docs/decisions/I-01.md` records
  the choices (folds balanced per stratum, two extra dev-sheet conditions, every configuration evaluated on D1's
  rows).
- **Inner metrics,** logged every quarter epoch (the per-epoch logs hid the early learning, `REPLICATION.md` §7):
  - matched-pair ROC AUC (positives against their slope-matched negatives: the hard negatives);
  - background ROC AUC (positives against unmatched background patches: the easy negatives that dominate a sheet);
  - BCE loss.
- **Selection score** (default, fixed before Night 1): the mean of matched-pair and background AUC on inner
  validation, at the kept checkpoint.
- **Outer estimates** (computed only after the selection freeze):
  - matched-pair ROC AUC, pooled over the 5 folds, with a sheet bootstrap (2,000 replicates);
  - **detection on dev sheets:** in each outer-test fold, 3 full sheets with ≥ 5 eligible polygons, drawn with a
    fixed seed among sheets that have no stage-1 sheet of another fold within 300 m (so no training patch of that
    fold's model can overlap a window). Score them like stage 2 (`landslide.stage2`) and pool the 15 sheets for
    P@R50, with a sheet bootstrap.
- **Seeds.** Screening: 1 seed. Confirmation: 2 seeds per fold (1 and 2, none shared with screening's seed 0, so
  the shortlist is re-tested from scratch; Mark, I-06). Final model: 3 seeds, ensembled as now.
- **Reference.** Configuration R0, the replication recipe, runs inside the same protocol, so every gain is measured
  against it on identical folds and data.

## 5. What can change (the screening list)

Default list for Night 1. I-01 may adjust it, and it is frozen in the commit before Night 1.

| Id | Change from R0 | Why |
| --- | --- | --- |
| R0 | none (the replication recipe on dataset D0) | reference |
| D1 | dataset D1: every feasible positive, 1:1 matched negatives, background equal in number to the positives | about 5× the data, against memorisation |
| S1 | D1 + shorter schedule: 12 epochs, warm-up ½ epoch, patience in quarter epochs | it learns within an epoch |
| S2 | S1 with lr 1e-4 | gentler fine-tuning |
| W1 | S1 + weight decay 0.05 + dropout 0.3 before the head | regularisation |
| A1 | S1 + translation jitter ±8 px and small per-channel noise, on top of D4 | augmentation |
| A2 | W1 + A1 | combined |
| B1 | S1 on ResNet-34 (fixed in I-00) | capacity (scope M3) |
| P1 | S1 with sampling weighted by stratum (shares ∝ √size; I-01) | the flysch of the Zlín region dominates D1 |

Ranking rule (fixed in advance): the mean selection score over the screened folds. The shortlist is R0 plus the
top 3 of the others that pass the M1 guard. Ties within 0.005 go to the simpler configuration (fewer changes from
R0).

## 6. The three nights

| Night | Runs | Estimated time (I-06) [I] | Produces |
| --- | --- | --- | --- |
| 1 · Screening | the §5 list × outer folds 0 and 1 × seed 0 (18 trainings) | 2.5–4.5 h; took 4.9 h [E] | inner metrics only |
| 2 · Confirmation | shortlist (R0 + 3) × 5 outer folds × seeds 1 and 2 (40 trainings) + dev-sheet scoring | 7–11 h with three ¼-epoch challengers, up to ~14 h if D1 and B1 are both shortlisted: plan on two evenings (the runner resumes) | inner metrics; outer predictions written, not evaluated |
| 3 · Final | the chosen configuration on all stage-1 data × 3 seeds + scoring of the 20 reserved sheets | 0.75–2 h | the final model and the one-time reserved-sheet result |

Between the nights:
- **After Night 1:** rank and shortlist by the rule; commit the shortlist.
- **After Night 2:** choose the final configuration by the mean inner selection score over the 5 folds; commit the
  **selection freeze**. Only then compute and report the outer estimates (pooled AUC, dev-sheet P@R50) for every
  shortlisted configuration against R0.
- **Before Night 3:** commit a short pre-registration of the final check: the chosen configuration, the comparison
  (P@R50 on the 20 reserved sheets against the replication model's 0.581, with a paired sheet bootstrap), and the
  words to be used for "improved", "no clear change" and "worse". Report the result whatever it is.

Time estimates (I-06) use speeds measured at full size on the RTX 3060 (`scripts/probe_improve_speed.py`, run
outer_0) [E]: R0 70 s per D0 epoch, of which 6.5 s training (1,150 rows/s) and 63 s for its four quarter-epoch
evaluations (7,603 rows × 8 views, 3,860 images/s); a D1 unit 27 s per quarter epoch on ResNet-18 (13 s training at
670 rows/s, about half of it waiting for the disk; 14 s evaluation) and 38 s on ResNet-34; a run's normalisation
pass 46 s; sheet scoring 373 windows/s per seed. Where training stops is a guess [I]: R0 after 16–21 epochs, as the
replication's stage-2 units did; D1 after 9–14 epochs; the ¼-epoch configurations after 12–24 checks. If nothing
stopped early, Night 1 would take about 9 h and finish on a second invocation. Details in `docs/decisions/I-06.md`.

## 7. Task cards

One card per agent (or per sitting). Each ends with commits on a branch `improve-<nn>-<name>` cut from `main`, a PR
for Mark, and a short summary. Record every interpretation in `docs/decisions/I-<nn>.md`.

### I-00 · Confirm the decisions · S
Ask Mark about M1–M4 (§2) and the §5 list. Record the answers. Nothing else starts before this.

### I-01 · Protocol and config · M
- `configs/improve.json`: every value of §4–§6 (fold seed, inner rule, dev-sheet rule and seed, metrics, schedules,
  the configuration list as named overrides of R0, caps), with its own hash.
- Build the outer folds, inner blocks and dev sheets (CPU); write `data/improve/splits.json` and the tracked
  `results/improve/splits_summary.json` (counts only; sheet numbers and opaque block ids are fine, no geometry).
- `docs/IMPROVEMENT_PROTOCOL.md`: the protocol in one page, committed before any improvement training.

### I-02 · Dataset D1 and a streaming loader · L
- Build D1 with the existing sampling code, without the water-filling cap (all feasible points, k = 1–3 per polygon,
  ≥ 100 m apart), the same matching (look-alikes 12 %, levels 1–6), and background equal in number to the
  positives. If A1 is kept, extract larger patches (e.g. 166 px) so translation crops stay inside real data. Write
  everything under `data/improve/`.
- D1 is about 17 GB of float16, more than GPU memory (12 GB) and RAM (16 GB). Add a streaming data path from the
  memmap: a background thread prefetching batches, no DataLoader worker processes (Windows-safe), deterministic order
  per seed.
- Verify D1 like the replication dataset (`scripts/verify_dataset.py`, generalised): no NaN, alignment, patch rule.
- CPU builds run by the agent (about 1 h). If any read of `data/cache/` is denied, stop and tell Mark.
- **As built (I-02):** 53,115 patches (17,705 positives, as many matched negatives and background) at 166 px,
  20.5 GB, stored by outer fold and grouped by inner-validation runs; `scripts/build_d1.py`, `scripts/verify_d1.py`,
  `scripts/bench_d1_stream.py`; choices in `docs/decisions/I-02.md`.

### I-03 · Training upgrades · M
- Behind config switches: quarter-epoch evaluation and logging, step-based schedule and patience, head dropout,
  translation and noise augmentation, ResNet-34, class-balanced sampling, the streaming loader.
- **Regression test:** with R0's settings on D0, the new code must reproduce a replication unit bit for bit
  (e.g. `data/runs/a_f0_s0/history.csv`, `preds_test.csv`, `best.pt`), so R0 really is the replication recipe.
- The CNN must still never see a reserved-sheet window during training or selection.
- **As built (I-03):** `landslide.improve.train` (the switches; D0 keeps the replication's data path, D1 streams),
  `units` (rows; reserved sheets refused), `crops`, `model` (ResNet-34 weights fetched, sha256 in the config) and
  `regression`. The regression test passed on a_f0 seed 0 (`results/improve/regression_r0.json`); choices in
  `docs/decisions/I-03.md`.

### I-04 · Dev-sheet detection · S
Score arbitrary sheets with the stage-2 code (lattice, TTA, seed ensemble, NMS, matching, P@R50) and pool them, with
a sheet bootstrap. Unit tests on toy rasters, as in P1-12.
- **As built (I-04):** `landslide.improve.detect`: `score_sheets` (Night 2; no metric), `evaluate` and `difference`
  (I-08, after the freeze); reserved sheets refused unless Night 3 asks. The 15 dev sheets hold 109,567 windows.
  Choices in `docs/decisions/I-04.md`.

### I-05 · Night runner · M
`scripts/run_improve.py --night {1,2,3}`, built on the replication runner's parts (`landslide.preflight`,
`winawake`, the resume and cap logic): preflight under 60 s, offline after preflight, keep-awake, resumable, an 8 h
cap, logs, and `results/improve/night<n>_summary.json`. `--smoke` writes only under `data/improve/smoke/`. Night 3
refuses to run without the final pre-registration commit (as the replication runner refuses without the freeze).
- **As built (I-05):** `landslide.improve.runner` and `landslide.improve.preflight`. Night 2 scores each fold's dev
  sheets once that fold's units are done; Night 3 scores the reserved sheets and evaluates nothing (I-09 does, by the
  pre-registered rule); Night 3's smoke scores a dev sheet instead. Choices in `docs/decisions/I-05.md`.

### I-06 · Smoke test and the Night 1 freeze · S
Smoke-test every night's command on a tiny subset, measure speeds, replace the §6 estimates, freeze the screening
list and ranking rule in a commit, then **stop and give Mark the Night 1 command**.
- **As built (I-06):** the smoke audit found Night 2's smoke skipping its units (Night 1's had the same names) and
  the speed probe found a GPU memory peak that would have crashed Nights 2 and 3; both fixed. Night 2 uses seeds 1
  and 2 (Mark). `configs/improve.sha256` written. Choices and measurements in `docs/decisions/I-06.md`.

### I-07 · After Night 1 · S
Audit the run (every unit done, config hashes), rank by the rule, commit the shortlist, prepare Night 2. **Stop.**
- **As built (I-07):** Night 1 finished all 18 units in 4.9 h. `landslide.improve.audit` (reused by I-08) passed
  them; `scripts/shortlist_improve.py` applied the committed rule: **shortlist R0, D1, S1, W1**
  (`results/improve/shortlist.json`). Choices in `docs/decisions/I-07.md`.

### I-08 · After Night 2 · M
Audit, choose by the rule, commit the selection freeze, then compute the outer estimates for every shortlisted
configuration against R0 (`results/improve/cv_report.md`, `cv_metrics.json`). Commit the final pre-registration.
**Stop and give Mark the Night 3 command.**

### I-09 · After Night 3 · M
Audit; write `IMPROVEMENT.md`:
- every configuration tried, with its inner scores;
- the outer CV estimates against R0;
- the one-time reserved-sheet result against the replication model, in the pre-registered words;
- the learning curves, calibration (reliability) of the final model, caveats.

Keep the final model's stage-2 scores in `data/improve/stage2/` for the demo. **Stop.**

## 8. Gates

- **GI-0:** Mark has confirmed M1–M4 (I-00).
- **GI-1:** the regression test passes (I-03) and the protocol is committed (I-01) before any improvement training.
- **GI-2:** stop after I-06, I-07, I-08 and I-09; each night starts only when Mark runs it.
- **GI-3:** outer-test metrics only after the selection-freeze commit; reserved sheets only in Night 3, after the
  final pre-registration commit.

## 9. Risks

| Risk | Mitigation |
| --- | --- |
| D1 doesn't fit in memory | Streaming loader (I-02); smoke-test the memory peak |
| The Zlín flysch dominates D1 and the model leans on it | Report (b)-style transfer by kraj in the outer CV; P1 in the screening list |
| Night 2 runs past 8 h | The runner resumes the next night; reduce seeds only through a commit before the night starts |
| Small differences are noise | Seeds, sheet bootstraps, and the tie rule favour the simpler configuration |
| The improvement doesn't beat R0 on the reserved sheets | Report it plainly; the demo then uses the replication model |
| Circularity of the labels | Claims stay "agrees with the mapped landslides", never "detects landslides" (brief, "Claims") |
