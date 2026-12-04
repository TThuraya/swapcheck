#!/bin/bash
# Phase 11 queue A: design pilot (seed 1) then plain B0 for seeds 2-5. Run from the repo root.
set -e
export LAB_DATA=lab3 PYTHONPATH=.
C="--arch b0 --train corrABC_train --val corrABC_val --teacher zoo3_b2_decor_train_s1 --edits discovered --seed 1 --epochs 2 --lr 5e-5 --init zoo3_b0_corrABC_train_s1 --concepts phase_7_shortcut_finder/results/discovery/concept_model_Z04.npz"
python3 lab/train_cfd.py --name p11_P1_warm_s1 $C --alpha 0.5
python3 lab/train_cfd.py --name p11_P2_warm_noKD_s1 $C --alpha 0.0
python3 lab/train_cfd.py --name p11_P3_warm_self_s1 $C --alpha 0.5 --anchor init
python3 lab/train_cfd.py --name p11_P4_aug_warm_s1 $C --aug_only
echo PILOT_DONE
for k in 2 3 4 5; do
  python3 lab/train_lab_model.py --name zoo3_b0_corrABC_train_s$k --arch b0 --train corrABC_train --val corrABC_val --seed $k --epochs 6
done
echo QUEUE_A_DONE
