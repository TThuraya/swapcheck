"""Lab v3 ground truth: exact per-factor cue reliance from the seven-way counterfactual renders.

For scene s and factor k (A cart / decal, B person / panel, C forklift / bollard), with R the object's pixels in the
full render and the cue visible (at least 300 changed pixels between full and no_k):
  CR_k = mean p(object class) over R in full  -  the same in no_k (the cue truly removed by the simulator)
Also OR_o = p over R in full - p over R in no_<object> (exact object removal), for validity checks.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab_eval as L

FACTORS = {"A": ("cart", 4), "B": ("person", 5), "C": ("forklift", 6)}


def scenes(split, n=None):
    names = sorted({p.stem.split("_")[0] for p in (L.DATA / split / "rgb").glob("*_full.png")})
    return names[:n] if n else names


def truth(model, split, names):
    rows = []
    for s in names:
        full = L.rd(split, f"{s}_full"); lab = L.mk(split, f"{s}_full")
        vs = {k: L.rd(split, f"{s}_no_{k}") for k in FACTORS}
        vo = {o: L.rd(split, f"{s}_no_{o}") for o, _ in FACTORS.values()}
        ims = [full] + [vs[k] for k in FACTORS] + [vo[o] for o, _ in FACTORS.values()]
        p, _ = L.probs(model, ims, [4, 5, 6])
        for i, (k, (o, c)) in enumerate(FACTORS.items()):
            R = lab == c
            cue = (np.abs(full.astype(int) - vs[k].astype(int)).sum(-1) > 30) & ~L.dilate(R, 2)
            if R.sum() < 150 or cue.sum() < 300:
                continue
            ci = [4, 5, 6].index(c)
            pf = float(p[0, ci][R].mean())
            rows.append({"scene": s, "factor": k, "object": o, "obj_px": int(R.sum()), "cue_px": int(cue.sum()),
                         "p_full": pf, "CR_exact": pf - float(p[1 + i, ci][R].mean()),
                         "OR_exact": pf - float(p[4 + i, ci][R].mean())})
    return pd.DataFrame(rows)


def per_model(t, t_ref):
    """Mean candidate-minus-reference cue reliance per factor."""
    d = t.merge(t_ref, on=["scene", "factor"], suffixes=("", "_ref"))
    d["dCR"] = d.CR_exact - d.CR_exact_ref
    return d.groupby("factor").agg(dCR=("dCR", "mean"), n=("dCR", "size"), CR=("CR_exact", "mean"), CR_ref=("CR_exact_ref", "mean")).reset_index()
