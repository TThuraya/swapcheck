"""Gate 6: is each planted shortcut learned? Exact per-factor cue reliance of the pilot models on design_cf,
plus accuracy on correlated vs decorrelated validation (the shortcut's behavioural signature)."""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, "lab")
import lab_eval as L
import lab3_truth as T

R = Path("phase_6_lab_v3/results"); R.mkdir(parents=True, exist_ok=True)
models = {"ref": "p3_b2_decor_s100", "plain_b0": "p3_b0_decor_s100", "planted_b0": "p3_b0_corrABC_s100"}
names = T.scenes("design_cf")
truth, acc = {}, {}
for role, n in models.items():
    m = L.load({"name": n, "base": n})
    truth[role] = T.truth(m, "design_cf", names)
    truth[role].to_csv(R / f"pilot_truth_{role}.csv", index=False)
    a_c, _, _ = L.accuracy(m, "corrABC_val"); a_d, _, _ = L.accuracy(m, "decor_val")
    acc[role] = {"corr_val_miou": a_c["miou"], "decor_val_miou": a_d["miou"],
                 "corr_val_iou_cart_person_forklift": a_c["per_class_iou"][3:6], "decor_val_iou_cart_person_forklift": a_d["per_class_iou"][3:6]}
    del m
out = {"accuracy": acc, "per_factor": {}}
for role in ("plain_b0", "planted_b0"):
    pm = T.per_model(truth[role], truth["ref"])
    out["per_factor"][role] = pm.round(4).to_dict("records")
out["n_scenes_per_factor"] = truth["ref"].groupby("factor").size().to_dict()
gap = {f: [r["dCR"] for r in out["per_factor"]["planted_b0"] if r["factor"] == f][0] - [r["dCR"] for r in out["per_factor"]["plain_b0"] if r["factor"] == f][0] for f in "ABC"}
out["planted_minus_plain_dCR"] = gap
out["gate6_learned"] = {f: bool(g >= 0.05) for f, g in gap.items()}
json.dump(out, open(R / "gate6_pilot.json", "w"), indent=2, default=float)
print(json.dumps(out, indent=1, default=lambda x: round(float(x), 4)))
