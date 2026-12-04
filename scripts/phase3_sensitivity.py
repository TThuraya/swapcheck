"""Phase 3 EXPLORATORY robustness checks of the primary H3 statistic (not preregistered; labelled as such).
Is the direction effect a general signal, or does one recipe (input resolution) carry it?"""
import json
import numpy as np
import pandas as pd
from scripts.analyze_h3 import partial_spearman, cluster_boot

R = "phase_3_field_prediction/results/"
B = pd.read_csv(R + "h3_units_class_shift_shift600.csv")
A = pd.read_csv(R + "h3_units_candidate_shift_shift600.csv")
kind = A.set_index("candidate").kind
B["kind"] = B.candidate.map(kind)
covs = ["disagreement", "acc_loss"]
f = lambda y: (lambda d: partial_spearman(d[y].values, d.dir_obj.values, [d[c].values for c in covs]))
out = {}
subsets = {"all (preregistered)": B, "without resolution candidates": B[B.kind != "resolution"],
           "without architecture candidates": B[B.kind != "architecture"],
           "B5 family only": B[B.family == "b5"], "compression recipes only (no architecture, no resolution)": B[~B.kind.isin(["architecture", "resolution"])]}
for name, d in subsets.items():
    for y in ["L_weather", "L_all"]:
        est, lo, hi = cluster_boot(d, f(y), n_boot=2000)
        out[f"{name} | {y}"] = {"n_units": len(d), "n_candidates": d.candidate.nunique(), "est": round(est, 3), "lo": round(lo, 3), "hi": round(hi, 3)}
json.dump(out, open(R + "h3_sensitivity_EXPLORATORY.json", "w"), indent=2)
for k, v in out.items():
    print(f"{k:75s} n={v['n_units']:3d}/{v['n_candidates']:2d}  {v['est']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]")
