# Phase 7 preregistration: ShortcutFinder

Frozen 2026-10-10 before any zoo model is evaluated. Thresholds `thresholds.json`, zoo `zoo3.json`, code hashes
`frozen_hashes.json`. Design choices came from the design split only (phase 6 mechanics check).

## Question
Can the nuisance factors a smaller candidate newly relies on be found automatically, from the team's validation
images and the two models alone, without anyone naming them?

## Method (swapcheck/finder.py)
Mine SLIC superpixels in the 0-40 px context band around every object region (cart, person, forklift, goods;
floor and structure are context only), describe them by CIELAB mean and spread, gradient energy and
ground-truth class, cluster all pieces of the validation set into K = 24 concepts (k-means, seed 0). For every
(object region, concept present in its band), remove all pieces of that concept in the image (object pixels
untouched) with Telea and ring-mean fills, and record the drop in p(object class). Per (concept, class) cell with
at least 15 regions: candidate-minus-reference drop, image-cluster bootstrap 95 % CI (1,000 resamples). Score =
smaller of the two fills' lower bounds. A cell with score > 0.03 is a discovered shortcut ("flag").
Sham: the reference on JPEG-95 4:4:4 photos; any sham flag invalidates the run.

## Data and models
Team validation: data/lab3/corrABC_val (400 images; all three correlations present). Reference: B2 trained on
decorrelated data. 12 candidates (zoo3.json): single-factor planted B0 (A, B, C), all-factor planted B0, B1 and
B0 int4, and six models trained on decorrelated data (B0 x2 seeds, B1, B2 seed 2, B0 pruned 30 %, B2 int4).

## Procedure
1. `scripts/phase7_finder.py` (blind: reads no truth). Outputs committed and hashed.
2. `scripts/phase7_score.py`: truth from exact renders on test_cf; concept identity from colour rules on the
   validation images (evaluation only).

## Truth
Per (candidate, factor): dCR = mean over test_cf scenes of exact cue reliance minus the reference's.
LEARNED if dCR >= 0.05, NOT if dCR <= 0.02, AMBIGUOUS otherwise.
A concept IS cue k if at least 50 % of its validation pieces' pixels lie on cue k.

## Metrics and gate
- Recall@3: share of LEARNED (candidate, factor) pairs for which a flagged cell in the candidate's top 3 is cue
  k's concept and k's object class. Pass if >= 0.75.
- False-alarm rate: share of candidates with no LEARNED factor that have any flag. Pass if <= 0.25.
- No sham flag.
- Reported: stray flags (flags on concepts that are no cue, or on cues the candidate did not learn), including
  factor C, which phase 6 found is present but not learned.
Gate 7 passes if all three pass conditions hold.
