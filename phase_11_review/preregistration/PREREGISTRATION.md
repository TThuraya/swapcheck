# Phase 11 preregistration: reviewer response (seed replication, repair improvements, subtle-cue discovery)

Frozen 2026-11-30, before any phase 11 model is trained. Item 1 (the worked example, `results/example_scene.json`)
used only existing models and existing renders and is not part of the tests below.

## Study A: matched-seed replication of find-then-fix (reviewer point 3)
Seeds 1-5. Seed 1 is the existing phase 8 pair (S1 = zoo3_b0_corrABC_train_s1, S5 = cfd_S5_cf_found).
For each new seed k in 2..5, the full pipeline runs with nothing chosen by hand:
1. S1_k: plain B0 on corrABC_train, seed k, 6 epochs (lab/train_lab_model.py, as phase 7).
2. ShortcutFinder on S1_k vs the reference (zoo3_b2_decor_train_s1) on corrABC_val (400 images), phase 7
   thresholds unchanged (K 24, min regions 15, 1000 bootstrap, delta 0.03). Flagged concepts -> concept model.
3. S5_k: counterfactual distillation with the concepts flagged for S1_k, from scratch, seed k, phase 8 settings
   (6 epochs, alpha 0.5, beta 1, gamma 1, lr 1e-4). Concept masks are cached per (image, flip); the masks are a
   deterministic function of the image, so the method is unchanged.
If ShortcutFinder flags nothing for S1_k, S5_k cannot be trained and the seed counts as a pipeline failure.

Per run, the phase 8 success conditions, unchanged:
- shortcut removed: exact dCR for factor A on test_cf (800 scenes, vs the reference) <= 0.02;
- accuracy kept: corrABC_val mIoU no more than 1.0 below the matched S1_k.
Primary report: the number of seeds (out of 5) meeting both, and each separately; mean and range of dCR_A and of
the accuracy cost. Also reported: dCR_B, decor_val mIoU and cart IoU, stage 1 vs the reference (limit 2.0 mIoU).

## Study B: improving the repair (design on seed 1, confirmation on seeds 2-5)
Design pilot on seed 1 only. All variants start from the trained S1 (repairing the candidate the team already has),
use the discovered concepts flagged for it, 2 epochs, lr 5e-5, seed 1:
- P1 warm start, phase 8 loss (clean-image distillation to the teacher, alpha 0.5, beta 1, gamma 1);
- P2 warm start, no clean-image distillation (alpha 0);
- P3 warm start, clean-image distillation to the frozen original S1 (self-anchor, alpha 0.5), teacher for the edits;
- P4 baseline, augmentation without a teacher: CE on clean + CE on edited images (not selectable).
Selection (design data only: design_cf exact truth, 150 scenes; corrABC_val accuracy): among P1-P3 pick the variant
with dCR_A <= 0.02 on design_cf and the smallest corrABC_val drop vs S1; if none reaches 0.02, the smallest dCR_A.
The choice is written as an amendment before the confirmatory runs. Confirmation on seeds 2-5: the selected variant
(V_k, from S1_k) and the P4 baseline (AUG_k, from S1_k), judged by the Study A conditions on test_cf and
corrABC_val. Seed 1 results for P1-P4 are reported as design results, not as confirmation.
Product outcome reported for every repaired model: the SwapCheck verdict (discovery mode) against the reference.

## Study C: subtle-cue discovery (reviewer point 2)
A new planted cue that is less visually obvious (textured, low-saturation floor marking under the cart, wider
lighting range), new data rendered in Webots, a new 12-model zoo (4 trained on the cue, 8 not, some compressed).
Details are fixed in an amendment before any of these models is trained. ShortcutFinder thresholds are the phase 7
values above and are not changed. Reported: recall@3 of the planted cue among truly learned (candidate, cue) pairs
(truth from exact renders, learned = dCR >= 0.05), benign candidates with any flag, sham flags, one difficult case.

## Amendment 1 (2026-11-30, before any study C model is trained): study C details
- Cue: `CUE_HATCH`, a 1.6 m square of worn, faded-ochre 45-degree hatching on concrete-grey
  (`lab/webots/worlds/textures/worn_hatch.png`, mean colour within ~15 grey levels of the floor), under the cart
  in correlated scenes and on its own (p 0.6) in decorrelated scenes. The magenta decal, panel and bollard never appear.
- Data (`lab/webots/lab_config_v4.json`, controller `lab_capture4`): sdecor_train and scorr_train (3000 each,
  v3 lighting); sdecor_val (400, v3 lighting, training monitor only); scorr_val (400, held-out dim warm lighting,
  the discovery split) with Webots cue masks (pixels that change when only the cue is removed; evaluation only);
  stest_cf (600 scenes, held-out lighting, renders full / no_A / no_cart).
- Zoo: `zoo4.json`, 12 candidates (4 trained on the correlated set, 8 not; compressed variants included), reference
  B2 trained on sdecor_train. 6 epochs, as phase 7.
- Discovery: ShortcutFinder on scorr_val with the phase 7 thresholds (K 24, min regions 15, 1000 bootstrap,
  delta 0.03), committed before any truth is computed.
- Truth: exact dCR_A vs the reference on stest_cf; LEARNED if >= 0.05, NOT if <= 0.02, else AMBIGUOUS.
- Identity: a concept is the cue if >= 50 % of its validation pieces' pixels lie on the Webots cue mask.
- Hit: a flagged cell (score > 0.03) in the candidate's top 3 whose concept is the cue and whose class is cart.
- Reported: recall@3 over LEARNED candidates; benign candidates (no LEARNED cue) with any flag; sham flags.
  Phase 7 bars for reference (not pass/fail here): recall >= 0.75, benign false alarms <= 0.25.
- Difficult case (rule): the LEARNED candidate with the smallest finder score for the cue; if every LEARNED
  candidate is found, also the benign candidate with the highest top score.

## Amendment 2 (2026-12-01, after the seed 1 pilot, before any seed 2-5 repair is trained): study B variant
Pilot results on design_cf (150 scenes; not used for any reported test number) and corrABC_val, seed 1
(`results/pilot/pilot_design_cf.jsonl`). S1 corrABC_val mIoU = 94.16.

| variant | dCR_A | corrABC_val mIoU | drop vs S1 |
|---|---|---|---|
| P1 warm, teacher KD (alpha 0.5) | 0.006 | 93.95 | 0.21 |
| P2 warm, no KD (alpha 0) | 0.008 | 93.04 | 1.12 |
| P3 warm, self-anchor (alpha 0.5) | 0.014 | 94.17 | -0.01 |
| P4 augmentation only (baseline) | 0.105 | 94.42 | -0.26 |
| S5 (phase 8, from scratch) | 0.012 | 93.02 | 1.14 |

Rule applied: P1-P3 all reach dCR_A <= 0.02; the smallest accuracy drop is P3. **Selected: P3** (warm start from
the model under repair, 2 epochs, lr 5e-5, clean-image KD anchored to the frozen initial model, alpha 0.5,
beta 1, gamma 1). Confirmation on seeds 2-5 uses `selected_variant.args` / `.tag` and AUG_k, exactly as
specified above. Observation (not a test): augmentation alone leaves most of the shortcut (0.105 vs 0.142).

## Amendment 3 (2026-12-01, after study C was scored, before any ladder data is rendered): cue strength ladder
Reason: in study C no model learned the faint hatch (largest exact dCR_A +0.016 < 0.05), so recall@3 is undefined
(0/0). Study C is reported exactly as specified above. This amendment adds two stronger versions of the same hatch to
find where the cue starts to be learned and whether the finder detects it there.

- Strength measure: median per-pixel change (max over RGB, grey levels) where the hatch is removed and the scene
  re-rendered, over scenes with > 300 changed pixels (> 12 levels). Faint hatch (L0, study C): 24 on stest_cf;
  phase 7 magenta decal: 92 on lab3 test_cf.
- Calibration (done before this amendment, on 30 scenes with seed base 39000000, used for nothing else;
  `phase_11_review/calibration/`): paint colour / opacity candidates gave 24, 28.5, 39, 46, 54, 55, 56 (the renderer
  saturates near 55 for this pattern under the held-out lighting). Chosen: **L39** = hatch_L39.png (paint (200,170,70),
  full opacity, no wear; 39) and **L54** = hatch_L54.png ((250,215,0), full opacity, no wear; 54).
  Pattern, size, placement and scene logic are unchanged (`scripts/phase11_make_hatch.py`).
- Data per level (`lab/webots/lab_config_v4_L*.json`, worlds `lab_counterfactual_v4_L*.wbt`): scorr_train (3000),
  scorr_val (400, held-out lighting, cue masks), stest_cf (600, held-out lighting), **with the same scene seeds as
  study C**, so within a scene only the hatch differs between levels.
- Zoo per level (`zoo4_L39.json`, `zoo4_L54.json`): two B0 trained 6 epochs on that level's scorr_train (seeds 1, 2;
  monitor split data/lab4 sdecor_val) and the int4 copy of seed 1; benign controls reused from zoo4 (C05, C06, C09,
  C10; never trained with this cue correlated); reference REF4. 7 candidates per level.
- Discovery, truth, identity, hit and reporting: exactly as amendment 1, per level, with the phase 7 thresholds;
  discovery outputs are committed before truth is computed.
- Reported: per level (L0, L39, L54) the number of LEARNED candidates, recall@3 among them, benign candidates with any
  flag, sham flags; and the finder cue score against exact dCR_A over all levels.
- Difficult case (rule, pooled over L39 and L54): the LEARNED candidate with the smallest finder cue score; if every
  LEARNED candidate is found, the found one with the smallest exact dCR_A (closest to the learning threshold).
- Benign controls in the ladder saw the hatch only in its faint, decorrelated form; this is stated as a limitation.
