# Phase 2 preregistration: field pilot for H1

Frozen 2026-10-09 before any confirm-split result exists. Thresholds: `thresholds.json`.
Code and data hashes: `frozen_hashes.json`. Calibration used only the 200-image design split
(phase_1_frame_audit/results/*_design*), which never enters a gate decision.

## Question
H1: do some compressed segmentation models within 1 mIoU point of their reference rely on different
evidence, measured by counterfactual interventions, beyond the noise of an equivalent sham?

## Setting (changed from the proposal, see registry/issues.csv I01)
- Data: ADE20K SceneParsing validation (2,000 images, 150 classes; public). Split by seed 20261009 into
  design (200) and confirm (1,800). Reliance subset: 300 confirm images (seed 20261010).
- Models: SegFormer B0-B5 ADE20K checkpoints (revisions in registry/models.json).
- Two families, each judged against its own reference: B5 (reference b5_ref) and B2 (reference b2_ref).
- Candidates: the fixed list in swapcheck/candidates.py (architecture B0-B4; fp16; weight-only int8; W8A8
  dynamic; int4 group 128 and 32; unstructured magnitude pruning 20/30/50 %; input resolution 512/384).
  Quantisation is simulated; pruning is not fine-tuned. Nothing is added or removed after this point.

## Measures
For each target region R (largest connected component of a ground-truth class covering 0.5-20 % of the
image; up to 3 per image, distinct classes, seeded) and each model, p = mean softmax p(class) over R on a
fixed 512x512 grid.
- D_obj = p(clean) - p(object removed); fills: Telea inpainting, ring-mean colour.
- D_ctx = p(clean) - p(context removed, region + 8 px ring kept); fills: flat ImageNet-mean, pixel shuffle.
- D_null = p(clean) - p(same-shape region elsewhere removed); locality control.
Per region, candidate minus reference (Delta), restricted to regions where both models have p(clean) >= 0.5.
Edits failing the pixel QA (swapcheck/interventions.py qa_edit) are excluded.
Uncertainty: 95 % percentile bootstrap resampling images (2,000 resamples, seed 0).

## Sham
Same reference model on the source photo JPEG-encoded at quality 95 before editing (sham v2; v1 was
rejected on the design split, issue I06).

## Validity controls (per family; if any fails, H1 is INDETERMINATE for that family)
V1 edit effect: reference mean D_obj and mean D_ctx >= 0.10 for every fill.
V2 locality: |reference mean D_null| <= 0.25 x reference mean D_obj, per fill.
V3 sham: the sham shows no systematic signed shift (rule below).

## Decision rules
Accuracy-equivalent: candidate mIoU on the 1,800 confirm images >= reference mIoU - 1.0.
Primary, per candidate and measure (D_obj, D_ctx):
- DIVERGED if, in both fills, the candidate's mean |Delta| 95 % CI lower bound > 2 x the sham's mean |Delta|
  CI upper bound.
- EQUIVALENT if, in both fills, the candidate's CI upper bound <= 2 x the sham's CI upper bound.
- UNRESOLVED otherwise.
Secondary (direction): SHIFT+/SHIFT- if both fills' signed-mean CIs exclude 0 with the same sign and
|mean| >= 0.02; NONE if both CIs lie within +-0.02; UNRESOLVED otherwise.

## H1 verdict
- CONFIRMED if at least one accuracy-equivalent, non-sham candidate is DIVERGED on D_obj or D_ctx and the
  family's controls pass.
- BOUNDED NEGATIVE if every accuracy-equivalent candidate is EQUIVALENT on both measures; the bound is
  2 x the sham's CI upper bound.
- INDETERMINATE otherwise.
Gate 2: CONFIRMED -> continue to phase 3. BOUNDED NEGATIVE -> report and stop. INDETERMINATE -> one
diagnosis round on the design split, then re-decide.

## Preregistered descriptive analyses (no gate depends on them)
1. Divergence ratio (mean |Delta| / sham mean |Delta|) against |mIoU gap| across all candidates
   (Spearman); does accuracy rank reliance change?
2. Clean pixel disagreement with the reference on the reliance images, against the divergence ratio.
3. Per-class divergence for classes with >= 15 eligible regions (exploratory, labelled as such).

## Not done in this phase
No corrupted or shifted data is evaluated, so the H3 test in phase 4 stays blind.
