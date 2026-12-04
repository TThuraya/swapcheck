"""Phase 11 (reviewer response), item 1: one worked example of what SwapCheck measures.

One test_cf scene rendered twice by Webots at the same pose: with the floor marking and with it removed. For the
reference (teacher B2), the plain B0 (S1) and the repaired B0 (S5) we report mean p(cart) over the cart's pixels in
both renders and the drop. The scene is chosen by a fixed rule, not by eye: among scenes with a cart of at least 1500
pixels, the one whose (reference drop, S1 drop) pair is closest to the medians over all scenes with the cue visible,
in units of each drop's interquartile range (a typical case for both models).
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, "lab")
from swapcheck.audit import LabModel, _free
import lab3_truth as T

P = Path("phase_11_review"); C = P / "results/cache"
MODELS = {"REF": "zoo3_b2_decor_train_s1", "S1": "zoo3_b0_corrABC_train_s1", "S5": "cfd_S5_cf_found", "P3": "p11_P3_warm_self_s1"}
names = T.scenes("test_cf")
truth = {}
for k, base in MODELS.items():
    f = C / f"truth_{base}.csv"
    if not f.exists():
        m = LabModel({"id": k, "base": base})
        T.truth(m.m, "test_cf", names).to_csv(f, index=False); del m; _free()
    truth[k] = pd.read_csv(f, dtype={"scene": str})
A = {k: t[t.factor == "A"].set_index("scene") for k, t in truth.items()}
d = A["S1"][["obj_px", "p_full", "CR_exact"]].join(A["REF"][["p_full", "CR_exact"]], rsuffix="_ref").join(
    A["S5"][["p_full", "CR_exact"]], rsuffix="_s5").join(A["P3"][["p_full", "CR_exact"]].add_suffix("_p3"))
d["dCR"] = d.CR_exact - d.CR_exact_ref
mean = float(d.dCR.mean())
big = d[d.obj_px >= 1500]
z = sum(((big[c] - d[c].median()) / (d[c].quantile(.75) - d[c].quantile(.25))) ** 2 for c in ("CR_exact_ref", "CR_exact"))
pick = z.idxmin()
r = d.loc[pick]
out = {"scene": pick, "rule": "cart >= 1500 px; (REF drop, S1 drop) closest to their medians, IQR units",
       "mean_dCR_S1_all_scenes": mean, "n_scenes": int(len(d)), "median_drop": {"REF": float(d.CR_exact_ref.median()), "S1": float(d.CR_exact.median()), "S5": float(d.CR_exact_s5.median()), "P3": float(d.CR_exact_p3.median())}, "cart_px": int(r.obj_px),
       "models": {k: {"base": MODELS[k], "p_with": float(r[f"p_full{s}"]), "p_without": float(r[f"p_full{s}"] - r[f"CR_exact{s}"]),
                      "drop": float(r[f"CR_exact{s}"])} for k, s in (("REF", "_ref"), ("S1", ""), ("S5", "_s5"), ("P3", "_p3"))}}
for k in ("S1", "S5", "P3"):
    out["models"][k]["extra_drop_vs_ref"] = out["models"][k]["drop"] - out["models"]["REF"]["drop"]
    out["models"][k]["mean_extra_drop_all_scenes"] = float((A[k].CR_exact - A["REF"].CR_exact).mean())
json.dump(out, open(P / "results/example_scene.json", "w"), indent=2)
print(json.dumps(out, indent=2))
