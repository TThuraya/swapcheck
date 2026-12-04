"""Phase 4, step 1 (BLIND): SwapCheck verdicts for every zoo candidate from the team's validation images only
(corr_val). Reads no simulator counterfactual and no training-set identity: models are addressed by zoo id.

  LAB_DATA=lab2 python scripts/phase4_verdicts.py

Writes phase_4_known_answer_lab/results/verdicts.csv (+ per-cell tables). Commit before running phase4_truth.py.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, "lab")
import lab_eval as L
from swapcheck.reliance import compare
from swapcheck.metrics import cluster_bootstrap

P = Path("phase_4_known_answer_lab"); R = P / "results"; R.mkdir(exist_ok=True)
TH = json.load(open(P / "preregistration/thresholds.json"))
ZOO = json.load(open(P / "preregistration/zoo.json"))
SPLIT = "corr_val"


def model_spec(c):
    return {"name": c["id"], "base": f"zoo_{c['arch']}_{c['train']}_s{c['seed']}", "recipe": c.get("recipe", {})}


def cells_generic(ref_df, cand_df):
    """Per class: signed shifts for D_obj, D_ctx, D_loc in both fills, cluster bootstrap over images."""
    m = compare(ref_df, cand_df, TH["min_p"])
    rows = []
    for cls, g in m.groupby("cls"):
        if len(g) < TH["min_regions"]:
            continue
        for meas, fills in (("D_obj", ("telea", "ringmean")), ("D_ctx", ("flat", "shuffle")), ("D_loc", ("flat", "shuffle"))):
            for f in fills:
                col = f"delta_{meas}_{f}"
                sub = g[[col, "image"]].dropna()
                est, lo, hi = cluster_bootstrap(sub[col], sub.image, n_boot=TH["n_boot"])
                rows.append({"cls": cls, "measure": meas, "fill": f, "n": len(sub), "est": est, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def generic_trigger(cells):
    """Context-ward shift on some class, in both fills: D_ctx or D_loc up by > delta, or D_obj down by > delta."""
    d = TH["delta"]
    hits = []
    for (cls, meas), g in cells.groupby(["cls", "measure"]):
        if len(g) < 2:
            continue
        if meas in ("D_ctx", "D_loc") and (g.lo > d).all():
            hits.append(f"class {cls}: {meas} up")
        if meas == "D_obj" and (g.hi < -d).all():
            hits.append(f"class {cls}: object reliance down")
    return hits


def cells_factor(ref_f, cand_f):
    d = cand_f.merge(ref_f, on=["image", "item", "cls", "factor"], suffixes=("", "_ref"))
    rows = []
    for (fac, cls), g in d.groupby(["factor", "cls"]):
        if len(g) < TH["min_regions"]:
            continue
        for how in ("telea", "ringmean"):
            est, lo, hi = cluster_bootstrap(g[f"FR_{how}"] - g[f"FR_{how}_ref"], g.image, n_boot=TH["n_boot"])
            rows.append({"factor": fac, "cls": cls, "fill": how, "n": len(g), "est": est, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def factor_trigger(cells):
    return [f"{fac} / class {cls}: more reliance" for (fac, cls), g in cells.groupby(["factor", "cls"])
            if len(g) == 2 and (g.lo > TH["delta"]).all()]


def verdict(hits, sham_hits, n_cells):
    if sham_hits or n_cells == 0:
        return "NOT ENOUGH EVIDENCE"
    return "DON'T SWAP" if hits else "SWAP"


def main():
    frames = [p.stem for p in sorted((L.DATA / SPLIT / "rgb").glob("*.png"))]
    prep_g = L.check_regions(SPLIT, frames)
    prep_f = L.factor_prepare(SPLIT, frames)
    ref = L.load(model_spec(ZOO["reference"]))
    ref_g, ref_f = L.run_check(ref, prep_g), L.run_factor(ref, prep_f)
    sham_g, sham_f = L.run_check(ref, prep_g, sham=True), L.run_factor(ref, prep_f, sham=True)
    acc_ref, am_ref, labs = L.accuracy(ref, SPLIT)
    del ref
    sham_cells_g, sham_cells_f = cells_generic(ref_g, sham_g), cells_factor(ref_f, sham_f)
    sham_cells_g.to_csv(R / "cells_generic_SHAM.csv", index=False); sham_cells_f.to_csv(R / "cells_factor_SHAM.csv", index=False)
    sham_hits_g, sham_hits_f = generic_trigger(sham_cells_g), factor_trigger(sham_cells_f)
    rows = []
    for c in ZOO["candidates"]:
        m = L.load(model_spec(c))
        cg, cf = cells_generic(ref_g, L.run_check(m, prep_g)), cells_factor(ref_f, L.run_factor(m, prep_f))
        cg.to_csv(R / f"cells_generic_{c['id']}.csv", index=False); cf.to_csv(R / f"cells_factor_{c['id']}.csv", index=False)
        acc, am, _ = L.accuracy(m, SPLIT)
        k = labs != L.IGNORE
        dis = float((am != am_ref)[k].mean())
        hg, hf = generic_trigger(cg), factor_trigger(cf)
        rows.append({"id": c["id"], "miou_gap": acc["miou"] - acc_ref["miou"], "cart_iou_gap": acc["cart_iou"] - acc_ref["cart_iou"],
                     "disagreement": dis,
                     "verdict_accuracy": "SWAP" if acc["miou"] - acc_ref["miou"] >= -TH["acc_margin"] else "DON'T SWAP",
                     "verdict_disagreement": "SWAP" if dis <= TH["dis_max"] else "DON'T SWAP",
                     "verdict_generic": verdict(hg, sham_hits_g, len(cg)), "generic_triggers": "; ".join(hg),
                     "verdict_factor": verdict(hf, sham_hits_f, len(cf)), "factor_triggers": "; ".join(hf)})
        print(rows[-1], flush=True)
        del m
    v = pd.DataFrame(rows)
    v.to_csv(R / "verdicts.csv", index=False)
    json.dump({"sham_generic_triggers": sham_hits_g, "sham_factor_triggers": sham_hits_f, "ref_corr_val": acc_ref},
              open(R / "verdicts_controls.json", "w"), indent=2, default=float)
    print(v.to_string(index=False))


if __name__ == "__main__":
    main()
