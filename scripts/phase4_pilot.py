"""Phase 4 design pilot (design_cf + design slice only; never used for a gate decision).
Does the planted model learn the cue? Do inpainting estimates track exact counterfactuals? What does the check see?"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, "lab")
import lab_eval as L
from swapcheck.reliance import compare, shift_summary

import os
TAG = os.environ.get("PILOT_TAG", "pilot")
OUT = Path(f"phase_4_known_answer_lab/results/{TAG}"); OUT.mkdir(parents=True, exist_ok=True)
PFX = os.environ.get("PILOT_PREFIX", "pilot")
models = {"ref": f"{PFX}_b2_decor_s100", "null": f"{PFX}_b0_decor_s100", "planted": f"{PFX}_b0_corr_s100"}
scenes = L.cf_scenes("design_cf")
frames = [f"{s}_full" for s, _, _ in scenes]
prepared = L.check_regions("design_cf", frames)
summary = {"n_scenes": len(scenes)}
truth, checks = {}, {}
for role, name in models.items():
    m = L.load({"name": name, "base": name})
    t = L.truth_and_inpaint(m, "design_cf", scenes)
    t.to_csv(OUT / f"truth_{role}.csv", index=False); truth[role] = t
    checks[role] = L.run_check(m, prepared)
    if role == "ref":
        checks["sham"] = L.run_check(m, prepared, sham=True)
    acc_d, _, _ = L.accuracy(m, "decor_val"); acc_c, _, _ = L.accuracy(m, "corr_val")
    summary[role] = {"CR_exact": t.CR_exact.mean(), "OR_exact": t.OR_exact.mean(), "H_exact": t.H_exact.mean(),
                     "CR_inp_telea": t.CR_inp_telea.mean(), "OR_inp_telea": t.OR_inp_telea.mean(),
                     "corr_OR_inp_vs_exact": float(np.corrcoef(t.OR_inp_telea, t.OR_exact)[0, 1]),
                     "corr_CR_inp_vs_exact": float(np.corrcoef(t.CR_inp_telea, t.CR_exact)[0, 1]),
                     "decor_val_cart_iou": acc_d["cart_iou"], "corr_val_cart_iou": acc_c["cart_iou"],
                     "decor_val_miou": acc_d["miou"], "corr_val_miou": acc_c["miou"]}
    del m
for role in ("null", "planted"):
    d = truth[role].merge(truth["ref"], on="scene", suffixes=("", "_ref"))
    for q in ("OR", "CR"):
        summary[role][f"delta_{q}_exact"] = float((d[f"{q}_exact"] - d[f"{q}_exact_ref"]).mean())
        summary[role][f"delta_{q}_inp"] = float((d[f"{q}_inp_telea"] - d[f"{q}_inp_telea_ref"]).mean())
        summary[role][f"corr_delta_{q}_inp_vs_exact"] = float(np.corrcoef(d[f"{q}_inp_telea"] - d[f"{q}_inp_telea_ref"], d[f"{q}_exact"] - d[f"{q}_exact_ref"])[0, 1])
for role in ("sham", "null", "planted"):
    m = compare(checks["ref"], checks[role])
    s = shift_summary(m, 1000)
    s.to_csv(OUT / f"check_{role}.csv", index=False)
    cart = m[m.cls == L.CART]
    summary.setdefault(role, {})["check_cart_regions"] = len(cart)
    for col in ("delta_D_obj_telea", "delta_D_obj_ringmean", "delta_D_ctx_flat", "delta_D_ctx_shuffle", "delta_D_loc_flat", "delta_D_loc_shuffle"):
        if col in cart:
            summary[role][f"check_cart_{col}"] = float(cart[col].mean())
    s.to_csv(OUT / f"check_shifts_{role}.csv", index=False)
    per = m.groupby("cls")[[c for c in m if c.startswith("delta_D_")]].mean()
    per.to_csv(OUT / f"check_per_class_{role}.csv")
    summary[role]["check_all_mean_abs"] = float(s[s.measure.isin(["D_obj", "D_ctx"])].mean_abs_shift.mean())
json.dump(summary, open(OUT / "pilot_summary.json", "w"), indent=2, default=float)
print(json.dumps(summary, indent=1, default=lambda x: round(float(x), 4)))
