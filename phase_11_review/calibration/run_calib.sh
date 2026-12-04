#!/bin/bash
cd ~/swapcheck
for k in ${KS:-k0 k1 k2 k3}; do
  LAB_CONFIG=$PWD/phase_11_review/calibration/config_$k.json /Applications/Webots.app/Contents/MacOS/webots --batch --mode=fast --stdout --stderr --minimize lab/webots/worlds/lab_counterfactual_v4_$k.wbt 2>&1 | grep -E "job done|ALL_JOBS|Error|Traceback"
done
python3 - <<'PY'
import cv2, numpy as np, glob, json
res={}
import os
for k in os.environ.get('KS','k0 k1 k2 k3').split():
    D=f'/Users/thurayaalzubaidi/swapcheck/data/lab4_calib_{k}/calib/rgb'; c=[]; a=[]
    for f in sorted(glob.glob(D+'/*_full.png')):
        x=cv2.imread(f).astype(int); y=cv2.imread(f.replace('_full','_no_A')).astype(int); d=np.abs(x-y).max(-1); m=d>12
        if m.sum()>300: c.append(float(np.median(d[m]))); a.append(float(m.mean()))
    res[k]=dict(n=len(c), median_change=float(np.median(c)) if c else None, area=float(np.median(a)) if a else None)
    print(k,res[k])
json.dump(res,open('phase_11_review/calibration/calibration.json','w'),indent=1)
PY
