"""Reliance measures per region and candidate-vs-reference comparison.

For a region R of class c and a model, with p = mean softmax p(c) over R:
  D_obj  = p_clean - p_obj    drop when the object's own pixels are removed  (object reliance)
  D_ctx  = p_clean - p_ctx    drop when everything around it is removed      (context reliance)
  D_null = p_clean - p_null   drop when a same-size region elsewhere is removed (locality control)
  D_loc  = p_clean - p_loc    drop when only the local context band around R is removed (phase 4, opt-in)
Each is computed per fill; the two fills are analysed separately and must agree.
"""
import numpy as np
import pandas as pd

from .metrics import cluster_bootstrap
from .interventions import FILLS

MEASURES = {"obj": "D_obj", "ctx": "D_ctx", "null": "D_null", "loc": "D_loc"}


def region_table(df):
    """Long rows (image, region, version) -> one row per region with p_clean and drops per edit."""
    piv = df.pivot_table(index=["image", "region", "cls", "area"], columns="version", values="p").reset_index()
    valid = df[df.version != "clean"].pivot_table(index=["image", "region"], columns="version", values="edit_valid").reset_index()
    out = piv[["image", "region", "cls", "area", "clean"]].rename(columns={"clean": "p_clean"}).copy()
    for kind, fills in FILLS.items():
        for f in fills:
            v = f"{kind}_{f}"
            if v in piv:
                ok = piv[["image", "region"]].merge(valid[["image", "region", v]], how="left")[v].fillna(False).astype(bool).values
                out[f"{MEASURES[kind]}_{f}"] = np.where(ok, piv["clean"] - piv[v], np.nan)
    return out


def compare(ref_df, cand_df, min_p=0.5):
    """Paired per-region differences (candidate - reference), restricted to regions both models get right."""
    r, c = region_table(ref_df), region_table(cand_df)
    m = r.merge(c, on=["image", "region", "cls", "area"], suffixes=("_ref", "_cand"))
    m = m[(m.p_clean_ref >= min_p) & (m.p_clean_cand >= min_p)].copy()
    for kind, fills in FILLS.items():
        for f in fills:
            col = f"{MEASURES[kind]}_{f}"
            if f"{col}_ref" in m:
                m[f"delta_{col}"] = m[f"{col}_cand"] - m[f"{col}_ref"]
    return m


def shift_summary(m, n_boot=2000):
    """Mean signed shift and mean absolute shift per measure/fill, with image-cluster bootstrap CIs."""
    rows = []
    for kind, fills in FILLS.items():
        for f in fills:
            col = f"delta_{MEASURES[kind]}_{f}"
            if col not in m:
                continue
            sub = m[[col, "image"]].dropna()
            est, lo, hi = cluster_bootstrap(sub[col], sub.image, n_boot=n_boot)
            a_est, a_lo, a_hi = cluster_bootstrap(sub[col].abs(), sub.image, n_boot=n_boot)
            rows.append({"measure": MEASURES[kind], "fill": f, "n_regions": len(sub), "n_images": sub.image.nunique(),
                         "mean_shift": est, "ci_lo": lo, "ci_hi": hi,
                         "mean_abs_shift": a_est, "abs_ci_lo": a_lo, "abs_ci_hi": a_hi})
    return pd.DataFrame(rows)
