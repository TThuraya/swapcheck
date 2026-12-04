#!/bin/bash
# Phase 11 queue C (study C): train the zoo4 models once the lab v4 renders exist, then run blind discovery.
set -e
export LAB_DATA=lab4 PYTHONPATH=.
D=data/lab4
train() {  # name arch train seed
  while [ ! -f $D/$3/DONE ] || [ ! -f $D/sdecor_val/DONE ]; do sleep 60; done
  python3 lab/train_lab_model.py --name $1 --arch $2 --train $3 --val sdecor_val --seed $4 --epochs 6
}
train z4_b0_scorr_train_s1 b0 scorr_train 1
train z4_b0_sdecor_train_s1 b0 sdecor_train 1
train z4_b0_scorr_train_s2 b0 scorr_train 2
train z4_b0_sdecor_train_s2 b0 sdecor_train 2
train z4_b1_scorr_train_s1 b1 scorr_train 1
train z4_b1_sdecor_train_s1 b1 sdecor_train 1
train z4_b2_sdecor_train_s1 b2 sdecor_train 1
train z4_b2_sdecor_train_s2 b2 sdecor_train 2
echo ZOO4_TRAINED
while [ ! -f $D/scorr_val/DONE ] || [ ! -f $D/stest_cf/DONE ]; do sleep 60; done
python3 scripts/phase11_studyc.py discover
echo DISCOVERY_DONE
