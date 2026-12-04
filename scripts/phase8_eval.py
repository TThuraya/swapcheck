"""Phase 8 evaluation of the Counterfactual Distillation students against exact truth, accuracy and SwapCheck."""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, "lab")
from swapcheck.audit import LabModel, _free, audit
import lab3_truth as T

P = Path("phase_8_cf_distillation"); R = P / "results"; R.mkdir(exist_ok=True)
S = json.load(open(P / "preregistration/students.json")); TH = json.load(open(P / "preregistration/thresholds.json"))
entries = [{"id": "TEACHER", "base": S["teacher"]}] + \
          [{"id": s["id"], "base": s.get("base", f"cfd_{s['id']}")} for s in S["students"]] + \
          [{"id": S["upper_bound"]["id"], "base": S["upper_bound"]["base"]}]
names = T.scenes("test_cf")
rows, truth = [], {}
import os
CACHE = R / "cache"; CACHE.mkdir(exist_ok=True)
PARTIAL = "--partial" in sys.argv
for e in entries:
    tc, ac_p = CACHE / f"truth_{e['id']}.csv", CACHE / f"acc_{e['id']}.json"
    if tc.exists() and ac_p.exists():
        truth[e["id"]] = pd.read_csv(tc, dtype={"scene": str}); rows.append(json.load(open(ac_p))); continue
    if not (Path("data/lab_models") / e["base"] / "train_log.json").exists():
        print("not trained yet:", e["id"]); continue
    m = LabModel(e)
    truth[e["id"]] = T.truth(m.m, "test_cf", names); truth[e["id"]].to_csv(tc, index=False)
    ac, _, _ = m.L.accuracy(m.m, "corrABC_val"); ad, _, _ = m.L.accuracy(m.m, "decor_val")
    rows.append({"id": e["id"], "corr_val_miou": ac["miou"], "decor_val_miou": ad["miou"],
                 "decor_cart_iou": ad["per_class_iou"][3], "decor_person_iou": ad["per_class_iou"][4], "decor_forklift_iou": ad["per_class_iou"][5]})
    json.dump(rows[-1], open(ac_p, "w"))
    del m; _free()
    print(rows[-1], flush=True)
if PARTIAL:
    sys.exit(0)
A = pd.DataFrame(rows)
for e in entries[1:]:
    pm = T.per_model(truth[e["id"]], truth["TEACHER"]).set_index("factor")
    for k in "ABC":
        A.loc[A.id == e["id"], f"dCR_{k}"] = float(pm.loc[k, "dCR"])
cfg = {"name": "phase 8 students vs teacher", "model_type": "lab", "num_classes": 7,
       "dataset": {"type": "lab", "root": "data/lab3", "split": "corrABC_val"},
       "reference": {"id": "TEACHER", "base": S["teacher"], "description": "SegFormer-B2 teacher"},
       "candidates": [{"id": e["id"], "base": e["base"], "description": e["id"]} for e in entries[1:]],
       "factors": [{"name": "magenta floor marking", "rule": "magenta", "on_class": 1}, {"name": "cyan panel", "rule": "cyan", "on_class": 2},
                   {"name": "lime bollard", "rule": "lime", "on_class": 2}],
       "skip_classes": [1, 2], "class_names": {"3": "goods", "4": "cart", "5": "person", "6": "forklift"},
       "thresholds": {"acc_margin": 2.0, "dis_max": 0.05, "delta": TH["delta"], "min_regions": TH["min_regions"], "n_boot": TH["n_boot"]}}
rec, _, _ = audit(cfg, R / "audit_students")
A["verdict"] = A.id.map({c["id"]: c["verdict"] for c in rec["candidates"]})
A["triggers"] = A.id.map({c["id"]: "; ".join(f"{t['factor']}/{t['cls']}" for t in c["stage2"]["triggers"]) for c in rec["candidates"]})
s1 = float(A[A.id == "S1_plain"].corr_val_miou.iloc[0])
A["miou_drop_vs_S1"] = s1 - A.corr_val_miou
A["shortcut_A_removed"] = A.dCR_A <= TH["benign_dCR"]
A["accuracy_kept"] = A.miou_drop_vs_S1 <= TH["max_corr_miou_drop"]
A.to_csv(R / "students_eval.csv", index=False)
ok = A[A.id.isin(["S4_cf_named", "S5_cf_found"]) & A.shortcut_A_removed & A.accuracy_kept]
out = {"gate8_pass": bool(len(ok)), "passing": ok.id.tolist()}
json.dump(out, open(R / "phase8_decision.json", "w"), indent=2)
pd.set_option("display.width", 220)
print(A.round(3).to_string(index=False)); print(out)
