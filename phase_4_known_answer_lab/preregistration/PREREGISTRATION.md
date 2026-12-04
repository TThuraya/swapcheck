# Phase 4 preregistration: known-answer lab (Q1 validity, Q2 = H2 error rates)

Frozen 2026-10-10 before any zoo model is evaluated. Thresholds: `thresholds.json`. Zoo: `zoo.json`.
Data configs: `lab2_data_config.json` (lab v1, `lab_data_config.json`, was used only for pilot 1).
Design decisions came from two pilots on the design split (results/pilot, results/pilot2), never from zoo data.

## Lab
Webots warehouse (Milestone 1 scene randomiser, unchanged) with a planted cue: a magenta floor decal, labelled
floor (context). Static snapshots, 320x240. Exactness QA: identical robot pose across all four renders of a
scene; at most 3 changed pixels outside the removed cart's neighbourhood (results/lab_qa_full.json).
- decor_*: cue placed independently of the cart. corr_*: cue present exactly when the cart is, always under it.
- test_cf (600 scenes): cart on decal, rendered full / no_cart / no_cue / none at one pose. Ground truth only.
- corr_val (400): the team's validation set, drawn from the same correlated distribution as corr training.
- Carts 1.5-6.0 m from the camera (pilot 1 showed the shortcut is barely learned with near carts only).

## Zoo (zoo.json)
Reference: SegFormer-B2 trained on decor_train (seed 1). 12 candidates: B0/B1/B2, seeds, magnitude pruning 30 %,
int4 group-32 weights; 4 trained on corr_train (planted), 8 on decor_train. Candidates are addressed by id only.

## Procedure (order fixed)
1. `scripts/phase4_verdicts.py` computes every verdict from corr_val only. Its output is committed and hashed.
2. Only then `scripts/phase4_truth.py` computes ground truth from test_cf and joins it to the verdicts.

## Ground truth
dCR = mean over test_cf scenes of [cue reliance of candidate - cue reliance of reference], where cue reliance
= p(cart) over the cart's pixels in the full render minus the same in the exact no_cue render.
PLANTED if dCR >= 0.05; NULL if dCR <= 0.02; AMBIGUOUS otherwise (excluded from the rates, reported).

## Verdict variants (all computed on corr_val)
- Accuracy rule: SWAP if mIoU >= reference - 2.0.
- Disagreement rule: SWAP if the share of labelled pixels where candidate and reference disagree <= 0.05.
- Generic SwapCheck (phase 2-3 measures plus local context, edits reaching the object boundary): DON'T SWAP if
  some class with >= 15 eligible regions shows a context-ward shift in both fills (D_ctx or D_loc 95 % CI lower
  bound > 0.03, or D_obj CI upper bound < -0.03). NOT ENOUGH EVIDENCE if the sham triggers. Else SWAP.
- Named-factor SwapCheck (the reviewer names floor markings; masks by colour from the image): for each
  (factor, class) cell with >= 15 regions, DON'T SWAP if the candidate's factor reliance exceeds the reference's
  with 95 % CI lower bound > 0.03 in both fills (Telea, ring-mean). NOT ENOUGH EVIDENCE if the sham triggers or
  no cell qualifies. Else SWAP. Two factors: magenta marking (planted) and yellow marking (never planted).
- Sham: the reference on JPEG-95 4:4:4 photos, every edit redone on the encoded photo (issue I11).

## Q1 (measurement validity), on test_cf, all candidates pooled
Pearson r between inpainted and exact candidate-minus-reference reliance, per scene: object removal
(primary, pass if r >= 0.70) and cue removal with the cue's pixels known (reported).

## H2 / Gate 4
For each verdict variant: wrong-SWAP rate = share of PLANTED candidates given SWAP; correct-SWAP kept = share of
NULL candidates given SWAP (NOT ENOUGH EVIDENCE counts as not SWAP). H2 is met by a variant if wrong-SWAP <= 0.05
and correct-SWAP kept >= 0.80. Gate 4 passes if the named-factor variant meets H2 and Q1 object passes.
Also reported: AUROC of accuracy loss, disagreement and the factor statistic for PLANTED vs NULL, and each
candidate's cart-IoU change when the shortcut breaks (decor_val), the deployment outcome.

## Known limits, stated in advance
- 12 candidates: the rates are coarse (one wrong SWAP among 4 planted = 0.25).
- The named-factor check is told which factors to test; it cannot find a factor nobody named.
