#!/bin/bash
# Phase 11 queue B (study A + study B confirmation), seeds 2-5. Run from the repo root.
# Needs: QUEUE_A_DONE in queue_a.log, and preregistration/selected_variant.args (written with amendment 2).
set -e
export LAB_DATA=lab3 PYTHONPATH=.
P=phase_11_review
until grep -q QUEUE_A_DONE $P/logs/queue_a.log; do sleep 60; done
VARGS=$(cat $P/preregistration/selected_variant.args)   # e.g. "--alpha 0.5 --anchor init"
VTAG=$(cat $P/preregistration/selected_variant.tag)     # e.g. "P3"
python3 scripts/phase11_finder_seeds.py 2 3 4 5
echo FINDER_DONE
BASE="--arch b0 --train corrABC_train --val corrABC_val --teacher zoo3_b2_decor_train_s1 --edits discovered"
MODELS=""
for k in 2 3 4 5; do
  CM=$P/results/discovery_seeds/concept_model_S1_s$k.npz
  NF=$(python3 -c "import json;print(len(json.load(open('$P/results/discovery_seeds/flags.json'))['S1_s$k']))")
  if [ "$NF" = "0" ]; then echo "SEED $k PIPELINE_FAILURE (nothing flagged)"; continue; fi
  # Study A: phase 8 recipe from scratch (S5)
  python3 lab/train_cfd.py --name cfd_S5_s$k $BASE --concepts $CM --seed $k --epochs 6 --lr 1e-4 --alpha 0.5
  # Study B: selected warm-start variant and the augmentation-only baseline
  python3 lab/train_cfd.py --name p11_${VTAG}_s$k $BASE --concepts $CM --seed $k --epochs 2 --lr 5e-5 \
      --init zoo3_b0_corrABC_train_s$k $VARGS
  python3 lab/train_cfd.py --name p11_P4_aug_warm_s$k $BASE --concepts $CM --seed $k --epochs 2 --lr 5e-5 \
      --init zoo3_b0_corrABC_train_s$k --aug_only
  MODELS="$MODELS zoo3_b0_corrABC_train_s$k cfd_S5_s$k p11_${VTAG}_s$k p11_P4_aug_warm_s$k"
  echo SEED_${k}_TRAINED
done
python3 scripts/phase11_eval.py zoo3_b0_corrABC_train_s1 cfd_S5_cf_found p11_${VTAG}_s1 p11_P4_aug_warm_s1 $MODELS
echo QUEUE_B_DONE
