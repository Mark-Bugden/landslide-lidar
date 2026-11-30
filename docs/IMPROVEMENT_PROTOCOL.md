# Improvement protocol

How phase 3b looks for a better model than the replication's and measures it honestly. Every value is in
`configs/improve.json`; the reasons are in `docs/decisions/I-00.md` (Mark's decisions) and `I-01.md`. This page and
the config were committed before any improvement training. The configurations, seeds and ranking rule freeze in the
commit before Night 1, which writes the config hash to `configs/improve.sha256`. The replication record
(`configs/landslide.json`, `PREREGISTRATION.md`, `REPLICATION.md`, its results and `data/runs/`) is never changed.

## The goal

A model that finds the mapped landslides on whole map sheets better than the replication model, measured as
**precision at 50 % object recall (P@R50)**: scan a sheet, lower the threshold until half its mapped landslides are
found, and report the share of detections that hit one. The replication model scores 0.581 on the 20 reserved
sheets. The model learns to agree with the ČGS mappers, who drew the landslides on the same LiDAR data; claims stay
"agrees with the mapped landslides".

## Data kept apart

- **The 20 reserved sheets** stay outside every split, with the 150 m buffer, until the final check in Night 3.
- **Outer folds.** The 751 stage-1 sheets, in the replication's 166 blocks (15 km cells within the four strata), go
  to 5 folds, stratum by stratum, balancing eligible landslides: 2,906–2,967 per fold. Each fold is the test set
  once while the other four train. Nobody computes a metric on a test fold before the selection freeze.
- **Inner validation.** Within each run's training blocks, whole blocks are held out per stratum until they hold at
  least 15 % of that stratum's training landslides (17–22 % overall). Early stopping and every choice use only
  these.
- **Dev sheets.** Per test fold, 3 full sheets (at least 5 eligible landslides, fully valid terrain), more than
  300 m from every other fold's sheets and from the reserved sheets: 15 sheets with 360 mapped landslides, scored
  like stage 2 by their own fold's models.

## The configurations

| Id | Change from R0 |
| --- | --- |
| R0 | none: the replication recipe (ResNet-18, matched pairs plus background, dataset D0) |
| D1 | dataset D1: every feasible landslide point (17,705 against 3,566), 1:1 slope-matched negatives, as many background patches (53,115 patches) |
| S1 | D1, trained 12 epochs, warm-up ½ epoch, early-stopping checks every ¼ epoch with patience 8 checks |
| S2 | S1 with learning rate 1e-4 |
| W1 | S1 with weight decay 0.05 and dropout 0.3 before the head |
| A1 | S1 with random shifts of up to ±8 px and small Gaussian noise (σ 0.05 of each channel's spread) |
| A2 | W1 and A1 combined |
| B1 | S1 on ResNet-34 |
| P1 | S1 with each stratum sampled in proportion to the square root of its size |

Every configuration is scored on the same patches, D1's rows in the inner-validation blocks, so a gain is never an
artefact of a different validation set.

## How the choice is made

- **Inner metrics,** logged every ¼ epoch: matched-pair AUC (landslides against slope-matched look-alikes, the hard
  case), background AUC (against ordinary terrain, which fills most of a sheet) and loss.
- **Selection score:** the mean of the two AUCs at the kept checkpoint, averaged over a configuration's units
  (fold × seed).
- **Guard:** a configuration is out if its matched-pair AUC is more than 0.005 below R0's.
- **Rank rule:** the highest score wins. Scores within 0.005 of each other count as a tie, which goes to the
  configuration with fewer changes from R0, so at the final choice R0 wins any tie.
- **Night 1 (screening):** all 9 configurations × folds 0 and 1 × 1 seed. The shortlist is R0 plus the top 3.
- **Night 2 (confirmation):** the shortlist × 5 folds × 2 seeds (seeds 1 and 2: Night 1 used seed 0, so no Night 1
  result counts again). The top configuration is chosen and committed (the **selection freeze**); if it is R0
  there is no new model.
- **After the freeze:** the outer estimates for every shortlisted configuration against R0: the pooled matched-pair
  AUC and the P@R50 of the 15 dev sheets, each with a sheet bootstrap (2,000 replicates).

## The final check (Night 3)

The chosen configuration trains on all stage-1 data with 3 seeds. Before it runs, a short pre-registration fixes
the comparison (P@R50 on the 20 reserved sheets against the replication model's 0.581, paired sheet bootstrap) and
the words for "improved", "no clear change" and "worse". It runs once, and the result is reported whatever it is.
The demo uses the new model unless the check says "worse".

## Rules

Each night is started by Mark, capped at 8 h and resumable. Configurations, seeds and rules are committed before the
night that uses them and never changed after seeing its results. Every configuration tried is reported, including
the ones that lose.
