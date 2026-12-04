"""Phase 4 lab evaluation.

  truth     exact reliance from simulator counterfactuals (test_cf / design_cf quadruples)
  inpaint   the same quantities estimated by SwapCheck's image edits on the 'full' renders (Q1 validity)
  check     SwapCheck stage 2 on customer validation images only (no simulator): per-region responses
  accuracy  mIoU / cart IoU on a split; clean disagreement with a reference

All region scores are mean softmax p(class) over the region at frame resolution (240 x 320, fixed shapes).
"""
import json, sys
from pathlib import Path
import numpy as np
import cv2
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mps_patch  # noqa: F401
from train_lab_model import DATA, OUT as MODELS, DEVICE, IGNORE, NUM_CLASSES, to_input, miou
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swapcheck.models import fake_quant_weights, magnitude_prune, add_dynamic_act_quant
from swapcheck.interventions import select_regions, make_edits, qa_edit, fill_region, dilate, local_band

CART = 4
BATCH = 16


def load(spec):
    """spec: {name, base, recipe}. base = trained model dir name; recipe = compression applied after training."""
    m = SegformerForSemanticSegmentation.from_pretrained(MODELS / spec["base"]).eval().to(DEVICE)
    r = spec.get("recipe", {})
    if r.get("sparsity"):
        magnitude_prune(m, r["sparsity"])
    if r.get("w_bits"):
        fake_quant_weights(m, r["w_bits"], r.get("w_group"))
    if r.get("a_bits"):
        add_dynamic_act_quant(m, r["a_bits"])
    return m


@torch.no_grad()
def probs(model, ims, classes):
    """(N, len(classes), H, W) softmax probabilities for the requested classes, plus argmax maps."""
    ps, am = [], []
    for i in range(0, len(ims), BATCH):
        lg = F.interpolate(model(pixel_values=to_input(np.stack(ims[i:i + BATCH]))).logits, size=ims[0].shape[:2],
                           mode="bilinear", align_corners=False)
        ps.append(torch.softmax(lg, 1)[:, classes].cpu().numpy()); am.append(lg.argmax(1).cpu().numpy())
    return np.concatenate(ps), np.concatenate(am)


def rd(split, frame):
    return cv2.imread(str(DATA / split / "rgb" / f"{frame}.png"))[..., ::-1].copy()


def mk(split, frame):
    return cv2.imread(str(DATA / split / "masks" / f"{frame}.png"), cv2.IMREAD_UNCHANGED)


def jpeg(im, q=95):
    """Lab sham: JPEG at quality 95 WITHOUT chroma subsampling (4:4:4). 4:2:0 smears a cue's colour into the
    object's boundary pixels and fakes factor reliance (design pilot: +0.07); 4:4:4 does not (0.000)."""
    params = [cv2.IMWRITE_JPEG_QUALITY, q, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    return cv2.imdecode(cv2.imencode(".jpg", im[..., ::-1], params)[1], 1)[..., ::-1].copy()


def cf_scenes(split, n=None):
    scenes = sorted({p.stem.split("_")[0] for p in (DATA / split / "rgb").glob("*_full.png")})
    out = []
    for s in scenes[:n] if n else scenes:
        full, nocue = rd(split, f"{s}_full"), rd(split, f"{s}_no_cue")
        cart = mk(split, f"{s}_full") == CART
        cue = (np.abs(full.astype(int) - nocue.astype(int)).sum(-1) > 30) & ~dilate(cart, 2)
        if cart.sum() >= 150 and cue.sum() >= 300:  # cart and cue both clearly visible
            out.append((s, cart, cue))
    return out


def truth_and_inpaint(model, split, scenes, sham=False):
    """Per scene: exact and inpainted reliance of the cart region on the object and on the cue."""
    rows = []
    for s, cart, cue in scenes:
        v = {k: rd(split, f"{s}_{k}") for k in ("full", "no_cart", "no_cue", "none")}
        if sham:
            v = {k: jpeg(x) for k, x in v.items()}
        rng = np.random.default_rng(int(s))
        obj_m, cue_m = dilate(cart, 7), dilate(cue, 3) & ~cart
        edits = {"inp_obj_telea": fill_region(v["full"], obj_m, "telea", rng), "inp_obj_ringmean": fill_region(v["full"], obj_m, "ringmean", rng),
                 "inp_cue_telea": fill_region(v["full"], cue_m, "telea", rng), "inp_cue_ringmean": fill_region(v["full"], cue_m, "ringmean", rng)}
        names = list(v) + list(edits)
        p, am = probs(model, [v[k] for k in v] + [edits[k] for k in edits], [CART])
        r = {"scene": s, "cart_px": int(cart.sum()), "cue_px": int(cue.sum())}
        for i, k in enumerate(names):
            r[f"p_{k}"] = float(p[i, 0][cart].mean())
            r[f"frac_{k}"] = float((am[i][cart] == CART).mean())
        rows.append(r)
    d = pd.DataFrame(rows)
    d["OR_exact"] = d.p_full - d.p_no_cart
    d["CR_exact"] = d.p_full - d.p_no_cue
    d["H_exact"] = d.p_no_cart
    for f in ("telea", "ringmean"):
        d[f"OR_inp_{f}"] = d.p_full - d[f"p_inp_obj_{f}"]
        d[f"CR_inp_{f}"] = d.p_full - d[f"p_inp_cue_{f}"]
    return d


SPLIT_OF = {}


def check_regions(split, frames, seed=0):
    """Regions and edits for the stage-2 check, identical for every model."""
    out = []
    for fr in frames:
        SPLIT_OF[fr] = split
        img, lab = rd(split, fr), mk(split, fr).astype(np.uint8)
        lab = np.where(lab == 0, 255, lab).astype(np.uint8)
        rng = np.random.default_rng(seed * 1_000_003 + int(fr[:6]))
        regs = []
        for j, (cls, R) in enumerate(select_regions(lab, rng, max_regions=3, min_frac=0.005, max_frac=0.30)):
            erng = np.random.default_rng(seed * 7 + int(fr[:6]) * 10 + j)
            edits, obj_m, keep, null_m = make_edits(img, R, lab, cls, erng, local=True)
            masks = {"obj": obj_m, "ctx": ~keep, "null": null_m, "loc": local_band(R)}
            valid = {k: qa_edit(img, e, R, k.split("_")[0], masks[k.split("_")[0]])[0] for k, e in edits.items()}
            regs.append((j, cls, R, edits, valid))
        out.append((fr, img, regs))
    return out


def run_check(model, prepared, sham=False):
    """Long rows in the phase 2 format (image, region, cls, area, version, edit_valid, p, frac)."""
    rows = []
    for fr, img, regs in prepared:
        if not regs:
            continue
        src = jpeg(img) if sham else img
        versions = [("clean", None, src)]
        for j, cls, R, edits, valid in regs:
            if sham:  # sham v2: the photo is JPEG-encoded before editing and every edit is redone on it
                lab_ = np.where(mk(SPLIT_OF[fr], fr) == 0, 255, mk(SPLIT_OF[fr], fr)).astype(np.uint8)
                erng = np.random.default_rng(int(fr[:6]) * 10 + j)
                edits = make_edits(src, R, lab_, cls, erng, local=True)[0]
            versions += [(k, j, e) for k, e in edits.items()]
        classes = sorted({cls for _, cls, *_ in regs})
        p, am = probs(model, [v[2] for v in versions], classes)
        for j, cls, R, edits, valid in regs:
            ci = classes.index(cls)
            for k, (name, rj, _) in enumerate(versions):
                if rj not in (None, j):
                    continue
                rows.append({"image": fr, "region": j, "cls": cls, "area": int(R.sum()), "version": name,
                             "edit_valid": True if name == "clean" else valid[name],
                             "p": float(p[k, ci][R].mean()), "frac": float((am[k][R] == cls).mean())})
    return pd.DataFrame(rows)


def accuracy(model, split, frames=None):
    rgb = sorted((DATA / split / "rgb").glob("*.png"))
    if frames is not None:
        rgb = [x for x in rgb if x.stem in frames]
    ims = [cv2.imread(str(x))[..., ::-1].copy() for x in rgb]
    labs = np.stack([mk(split, x.stem) for x in rgb]).astype(np.int64)
    labs[labs == 0] = IGNORE
    _, am = probs(model, ims, [CART])
    m, iou = miou(am, labs)
    return {"miou": m, "cart_iou": iou[CART - 1], "per_class_iou": iou}, am, labs


# ------------------------------------------------------------------ named-factor check (variant B)
FACTORS = {  # colour rules on floor-class pixels, as a reviewer would segment "floor markings" from images
    "magenta_marking": lambda r, g, b: (r > 140) & (g < 100) & (b > 100) & (r - g > 90),
    "yellow_marking": lambda r, g, b: (r > 150) & (g > 130) & (b < 100) & (r - b > 90),
}
FACTOR_NEAR = 40   # px: a region is tested against a factor visible within this distance
FACTOR_MIN_PX = 150


def factor_masks(img, lab):
    r, g, b = (img[..., i].astype(int) for i in range(3))
    out = {}
    for name, rule in FACTORS.items():
        m = (lab == 1) & rule(r, g, b)
        # every fragment counts (pieces seen through or under an object are small but matter); the image
        # qualifies when the factor's total visible area is at least FACTOR_MIN_PX
        if m.sum() >= FACTOR_MIN_PX:
            out[name] = dilate(m, 2)
    return out


def factor_prepare(split, frames, seed=0):
    """Regions of every class (except floor, which contains the markings) near a visible factor, and the
    factor-removed edits (telea / ringmean inpainting of the factor pixels, region pixels never touched)."""
    out = []
    for fr in frames:
        img, lab = rd(split, fr), mk(split, fr).astype(np.uint8)
        labv = np.where(lab == 0, 255, lab).astype(np.uint8)
        fm = factor_masks(img, lab)
        if not fm:
            continue
        rng = np.random.default_rng(seed * 1_000_003 + int(fr[:6]))
        items = []
        for cls, R in select_regions(labv, rng, max_regions=6, min_frac=0.002, max_frac=0.30):
            if cls == 1:
                continue
            near = dilate(R, FACTOR_NEAR)
            for fname, F_ in fm.items():
                Fm = F_ & ~R   # the edit must reach the object's boundary: contact pixels carry the cue (pilot 2)
                if (Fm & near).sum() < 50:
                    continue
                edits = {f"{fname}__{how}": fill_region(img, Fm, how, rng) for how in ("telea", "ringmean")}
                items.append((cls, R, fname, edits, Fm))
        if items:
            out.append((fr, img, items))
    return out


def run_factor(model, prepared, sham=False):
    """sham: the photo is JPEG-encoded first and the same factor masks are re-inpainted on it (sham v2)."""
    rows = []
    for fr, img, items in prepared:
        src = jpeg(img) if sham else img
        ims, keys = [src], [None]
        for k, (cls, R, fname, edits, Fm) in enumerate(items):
            for name, e in edits.items():
                how = name.split("__")[1]
                ims.append(fill_region(src, Fm, how, np.random.default_rng(k)) if sham else e)
                keys.append((k, name))
        classes = sorted({it[0] for it in items})
        p, _ = probs(model, ims, classes)
        for k, (cls, R, fname, edits, Fm) in enumerate(items):
            ci = classes.index(cls)
            r = {"image": fr, "item": k, "cls": cls, "factor": fname, "area": int(R.sum()), "p_clean": float(p[0, ci][R].mean())}
            for i, key in enumerate(keys):
                if key and key[0] == k:
                    r["p_" + key[1].split("__")[1]] = float(p[i, ci][R].mean())
            rows.append(r)
    d = pd.DataFrame(rows)
    for how in ("telea", "ringmean"):
        d[f"FR_{how}"] = d.p_clean - d[f"p_{how}"]   # factor reliance: drop when the factor is removed
    return d
