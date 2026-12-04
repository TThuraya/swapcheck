#!/bin/bash
# Phase 11 queue L (amendment 3 ladder): render L39/L54, train, blind discovery (committed), then truth scoring.
set -e
cd ~/swapcheck
export PYTHONPATH=.
P=phase_11_review
for L in L39 L54; do
  LAB_CONFIG=$PWD/lab/webots/lab_config_v4_$L.json /Applications/Webots.app/Contents/MacOS/webots --batch --mode=fast \
    --stdout --stderr --minimize lab/webots/worlds/lab_counterfactual_v4_$L.wbt > $P/logs/render_$L.log 2>&1
  for j in scorr_train scorr_val stest_cf; do test -f data/lab4_$L/$j/DONE || { echo "RENDER_FAILED $L $j"; exit 1; }; done
  ln -sfn ../lab4/sdecor_val data/lab4_$L/sdecor_val
  echo RENDERED_$L
done
for L in L39 L54; do
  for s in 1 2; do
    LAB_DATA=lab4_$L python3 lab/train_lab_model.py --name z4${L}_b0_scorr_train_s$s --arch b0 --train scorr_train --val sdecor_val --seed $s --epochs 6
  done
  echo TRAINED_$L
done
for L in L39 L54; do
  LAB_DATA=lab4_$L STUDYC_ZOO=zoo4_$L.json STUDYC_OUT=results/studyc_$L python3 scripts/phase11_studyc.py discover
  git add $P/results/studyc_$L && git commit -q -m "Phase 11 ladder $L: blind ShortcutFinder discovery (before truth)"
  echo DISCOVERED_$L
done
for L in L39 L54; do
  LAB_DATA=lab4_$L STUDYC_ZOO=zoo4_$L.json STUDYC_OUT=results/studyc_$L python3 scripts/phase11_studyc.py score
  echo SCORED_$L
done
echo QUEUE_L_DONE
