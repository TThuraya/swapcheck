# Phase 8 preregistration: Counterfactual Distillation

Frozen 2026-10-11 before any student is evaluated (students were training; no student output had been read).
Students and teacher: `students.json`; thresholds: `thresholds.json`; trainer `lab/train_cfd.py`.

## Question
Can a small model trained on the team's correlated data be kept from inheriting the shortcuts, by distilling not
only the teacher's outputs but its reactions to counterfactual edits?

## Setting
Teacher: B2 trained on decorrelated data (zoo3 REF). Students: B0, trained on corrABC_train (all three cues
correlated), 6 epochs, seed 1. Edits during training reach the object boundary, two fills.
- S1 plain training (zoo3 Z04).  S2 ordinary distillation.  S3 + generic edits (object or local band removed).
- S4 + named-factor edits (magenta, cyan, lime colour rules).
- S5 + discovered edits: the concepts ShortcutFinder flagged for S1 (Z04) in phase 7 (no naming).
- Reference points: U = B0 trained on decorrelated data (what balanced data would give); the teacher.

## Measures
- Exact cue reliance vs the teacher on test_cf per factor (dCR, lab/lab3_truth.py).
- mIoU on the team's validation (corrABC_val) and on decorrelated validation (decor_val), and per-class IoU of
  cart, person and forklift on decor_val (the deployment where cues stop predicting objects).
- SwapCheck v1 verdict with the named factors on corrABC_val (stage 1 + stage 2), reference = teacher.

## Success (per student, primary for S4 and S5)
1. Shortcut removed: dCR for factor A <= 0.02 (benign level; S1 had +0.145).
2. Accuracy kept: corrABC_val mIoU no more than 1.0 below S1.
Reported: dCR for B and C, decor_val gains, verdicts, comparison with S2, S3 and U.
Gate 8 passes if S4 or S5 meets both success conditions.
