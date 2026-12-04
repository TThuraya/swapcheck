"""Phase 11 evaluation of lab v3 models (studies A and B): exact shortcut reliance and accuracy, cached per model.

  LAB_DATA=lab3 PYTHONPATH=. python3 scripts/phase11_eval.py <model dir> [<model dir> ...] [--design]

Per model: exact cue reliance vs the reference (zoo3_b2_decor_train_s1) per factor on test_cf (800 scenes; with
--design, on design_cf, 150 scenes), mIoU on corrABC_val and decor_val, cart IoU on decor_val. Results are cached in
phase_11_review/results/cache/ and printed as one JSON line per model.
"""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, "lab")
from swapcheck.audit import LabModel, _free
import lab3_truth as T

C = Path("phase_11_review/results/cache"); C.mkdir(parents=True, exist_ok=True)
REF = "zoo3_b2_decor_train_s1"


def truth(base, split):
    f = C / (f"truth_{base}.csv" if split == "test_cf" else f"truth_{base}_{split}.csv")
    if not f.exists():
        m = LabModel({"id": base, "base": base}); T.truth(m.m, split, T.scenes(split)).to_csv(f, index=False); del m; _free()
    return pd.read_csv(f, dtype={"scene": str})


def accuracy(base):
    f = C / f"acc_{base}.json"
    if not f.exists():
        m = LabModel({"id": base, "base": base})
        ac, _, _ = m.L.accuracy(m.m, "corrABC_val"); ad, _, _ = m.L.accuracy(m.m, "decor_val")
        json.dump({"corr_val_miou": ac["miou"], "decor_val_miou": ad["miou"], "decor_cart_iou": ad["per_class_iou"][3]}, open(f, "w"))
        del m; _free()
    return json.load(open(f))


def evaluate(base, split="test_cf"):
    pm = T.per_model(truth(base, split), truth(REF, split)).set_index("factor")
    return {"model": base, "split": split, **{f"dCR_{k}": float(pm.loc[k, "dCR"]) for k in "ABC"}, **accuracy(base)}


if __name__ == "__main__":
    split = "design_cf" if "--design" in sys.argv else "test_cf"
    for b in [a for a in sys.argv[1:] if not a.startswith("--")]:
        print(json.dumps(evaluate(b, split)), flush=True)
