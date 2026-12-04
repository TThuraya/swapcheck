# Phase 3 preregistration: field prediction test (H3)

Frozen 2026-10-10, before any shift600 result exists. Thresholds: `thresholds.json`. Hashes: `frozen_hashes.json`.
Code tested only on a design-split pilot (80 images, 5 models; results/shift_design_n80), which enters no decision.

## Why this phase exists
Gate 2 found that the size of a reliance change ranks candidates almost exactly like clean pixel disagreement
(Spearman 0.998). What reliance measures add is the direction of the change: 16 of 20 candidates rely less on
the object's own pixels. H3 asks whether that direction predicts failure under shift beyond what disagreement
and the accuracy gap already predict.

## Data
- Outcome images: shift600 = 600 confirm images NOT in the reliance subset (seed 20261011); predictors and
  outcomes never share an image.
- Conditions: clean, and six corruptions at severity 3 (imagecorruptions 1.1.2, deterministic seeding):
  weather = fog, frost, snow (primary); brightness, contrast, gaussian_noise (secondary).
- Models: the 20 candidates and 2 references of phase 2 (shams excluded). Nothing added or removed.

## Outcome
Excess loss L = points the candidate loses relative to its own reference under the condition, minus its clean
gap on the same 600 images, averaged over conditions. Positive = degrades more than the reference.
Per class k (unit B): the same on per-class IoU, in IoU points.

## Predictors (clean data only, all already computed in phase 2 or from clean images)
- acc_loss: reference minus candidate mIoU (or per-class IoU) on the 1,800 confirm images.
- disagreement: share of labelled clean pixels where candidate and reference disagree (reliance300; per class on
  that class's ground-truth pixels).
- magnitude: mean |Delta D| over D_obj and D_ctx fills.
- dir_obj: minus the mean signed Delta D_obj (positive = relies less on the object's own pixels).
- dir_ctx: mean signed Delta D_ctx (positive = relies more on context).

## Primary test
Unit B = (candidate, class) pairs with >= 10 eligible regions in reliance300 and the class present in shift600.
Statistic: partial Spearman correlation between dir_obj and L_weather, controlling for disagreement and
acc_loss (rank residuals). 95 % CI by bootstrap over candidates (2,000 resamples; classes move with their
candidate). Two-sided.
- CONFIRMED if the CI excludes 0 (the sign is reported, either sign counts).
- BOUNDED NEGATIVE if the CI lies inside (-0.15, 0.15).
- INDETERMINATE otherwise.

## Secondary (reported, no gate depends on them alone)
- Same partial correlation for dir_ctx and magnitude (magnitude is expected near 0 given Gate 2).
- Plain Spearman of each predictor with L_weather (unit B).
- Unit A (20 candidates): AUROC of each predictor for "L_weather > 1.0 point"; partial Spearman per predictor.
  The proposal's H3 margin (check beats accuracy by 0.05 AUROC) is reported here, flagged as low-powered (n=20).
- All of the above with L_all (six corruptions) instead of L_weather.

## Gate 3
- H3 CONFIRMED: direction carries information disagreement lacks. Build the known-answer lab (phase 4) to
  validate direction-based verdicts.
- BOUNDED NEGATIVE: report it. The product becomes a disagreement-based swap screen; explanations serve only to
  show reviewers why. The lab is then scoped down to what that product needs.
- INDETERMINATE: one diagnosis round (more classes via lower region threshold is NOT allowed post hoc; only
  severity-5 replication on the same images), then re-decide.
