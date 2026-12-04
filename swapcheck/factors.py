"""Named-factor reliance tests (SwapCheck stage 2).

A reviewer names a nuisance factor the deployment may break (here: floor markings, found by a colour rule on the
pixels of one ground-truth class). For every object region near a visible instance of the factor, the factor's
pixels are removed by two independent fills, and p(object class) over the region is compared before and after.
A candidate fails a factor when it relies on it more than the reference does (phase 4: 0/4 wrong SWAP, 8/8 kept).

Two rules learned in phase 4 are built in: the edit reaches the object's boundary (contact pixels carry the cue,
issue I10), and the sham is JPEG-95 without chroma subsampling (4:2:0 fakes colour-cue reliance, issue I11).
"""
import numpy as np
import cv2

from .interventions import select_regions, fill_region, dilate
from .metrics import cluster_bootstrap

# Colour rules validated against exact counterfactual masks in phase 4 (recall 0.99).
RULES = {
    "magenta": lambda r, g, b: (r > 140) & (g < 100) & (b > 100) & (r - g > 90),
    "yellow": lambda r, g, b: (r > 150) & (g > 130) & (b < 100) & (r - b > 90),
    # lab v3 (validated against exact cue masks on design_cf: cyan recall 0.98 / precision 0.98)
    "cyan": lambda r, g, b: (r < 90) & (g > 110) & (b > 110) & (g - r > 60) & (np.abs(g - b) < 50),
}
# rules that need the whole image (hue based); lime: recall 1.00 / precision 1.00 on design_cf
IMG_RULES = {
    "lime": lambda img: cv2.inRange(cv2.cvtColor(img, cv2.COLOR_RGB2HSV), (28, 110, 50), (55, 255, 255)).astype(bool),
}
FILLS = ("telea", "ringmean")


def factor_mask(img, label, factor):
    """Boolean mask of the factor's visible pixels, or None if it covers fewer than factor['min_px'] pixels."""
    if factor["rule"] in IMG_RULES:
        m = IMG_RULES[factor["rule"]](img)
    else:
        r, g, b = (img[..., i].astype(int) for i in range(3))
        m = RULES[factor["rule"]](r, g, b)
    if factor.get("on_class") is not None and label is not None:
        m &= label == factor["on_class"]
    return dilate(m, 2) if m.sum() >= factor.get("min_px", 150) else None


def jpeg444(im, q=95):
    p = [cv2.IMWRITE_JPEG_QUALITY, q, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    return cv2.imdecode(cv2.imencode(".jpg", im[..., ::-1], p)[1], 1)[..., ::-1].copy()


def prepare(items, factors, ignore=255, skip_classes=(), near=40, max_regions=6, seed=0):
    """items: list of (id, image, label). Returns per image the regions near each visible factor and the edits."""
    out = []
    for k, (iid, img, lab) in enumerate(items):
        masks = {f["name"]: factor_mask(img, lab, f) for f in factors}
        masks = {n: m for n, m in masks.items() if m is not None}
        if not masks:
            continue
        rng = np.random.default_rng(seed * 1_000_003 + k)
        regs = []
        for cls, R in select_regions(lab, rng, max_regions=max_regions, min_frac=0.002, max_frac=0.30, ignore=ignore):
            if cls in skip_classes:
                continue
            ring = dilate(R, near)
            for name, F in masks.items():
                Fm = F & ~R
                if (Fm & ring).sum() < 50:
                    continue
                regs.append({"cls": int(cls), "R": R, "factor": name, "Fm": Fm,
                             "edits": {h: fill_region(img, Fm, h, np.random.default_rng(len(regs))) for h in FILLS}})
        if regs:
            out.append((iid, img, regs))
    return out


def run(model, prepared, sham=False):
    """Rows: image, region index, class, factor, p_clean and p after each fill, factor reliance FR_<fill>."""
    import pandas as pd
    rows = []
    for iid, img, regs in prepared:
        src = jpeg444(img) if sham else img
        ims = [src]
        for j, r in enumerate(regs):
            for h in FILLS:
                ims.append(fill_region(src, r["Fm"], h, np.random.default_rng(j)) if sham else r["edits"][h])
        classes = sorted({r["cls"] for r in regs})
        p = model.probs(ims, classes)
        for j, r in enumerate(regs):
            ci = classes.index(r["cls"])
            row = {"image": iid, "item": j, "cls": r["cls"], "factor": r["factor"], "p_clean": float(p[0, ci][r["R"]].mean())}
            for h_i, h in enumerate(FILLS):
                row[f"FR_{h}"] = row["p_clean"] - float(p[1 + 2 * j + h_i, ci][r["R"]].mean())
            rows.append(row)
    return pd.DataFrame(rows)


def cells(ref_rows, cand_rows, min_regions=15, n_boot=2000):
    """Per (factor, class): candidate-minus-reference factor reliance per fill, image-cluster bootstrap CI."""
    import pandas as pd
    d = cand_rows.merge(ref_rows, on=["image", "item", "cls", "factor"], suffixes=("", "_ref"))
    out = []
    for (fac, cls), g in d.groupby(["factor", "cls"]):
        if len(g) < min_regions:
            continue
        for h in FILLS:
            est, lo, hi = cluster_bootstrap(g[f"FR_{h}"] - g[f"FR_{h}_ref"], g.image, n_boot=n_boot)
            out.append({"factor": fac, "cls": int(cls), "fill": h, "n": int(len(g)), "est": est, "lo": lo, "hi": hi})
    return pd.DataFrame(out, columns=["factor", "cls", "fill", "n", "est", "lo", "hi"])


def triggers(cell_table, delta):
    """Cells where the candidate relies on the factor more than the reference, in both fills (CI lower bound > delta)."""
    hits = []
    for (fac, cls), g in cell_table.groupby(["factor", "cls"]):
        if len(g) == len(FILLS) and (g.lo > delta).all():
            hits.append({"factor": fac, "cls": int(cls), "est": float(g.est.mean()), "lo": float(g.lo.min())})
    return hits
