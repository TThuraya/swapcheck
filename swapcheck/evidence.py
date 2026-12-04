"""Evidence for the one-page report: plain-language pattern names, example pieces and a before/after edit.

Everything here is picked from data the audit already computed; nothing is re-measured. Arrays are saved to
<out>/evidence/*.npz so the report can be re-drawn without re-running the audit.
"""
import colorsys
from pathlib import Path
import numpy as np
import cv2

from .interventions import fill_region, dilate

HUES = [(15, "red"), (40, "orange"), (65, "yellow"), (95, "lime"), (150, "green"), (195, "cyan"), (255, "blue"),
        (290, "purple"), (345, "magenta"), (361, "red")]


def colour_name(rgb):
    r, g, b = (np.asarray(rgb, float) / 255).tolist()
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if v < 0.2:
        return "black"
    if s < 0.2:
        return "white" if v > 0.85 else "light grey" if v > 0.5 else "dark grey"
    deg = h * 360
    return next(n for lim, n in HUES if deg < lim)


def describe(rgb, piece_cls, class_names):
    return f"{colour_name(rgb)} patches on the {class_names.get(int(piece_cls), f'class {piece_cls}')}"


def crop(img, mask, out=(160, 120), pad=30):
    """A 4:3 crop around mask, resized to `out` (w, h); returns (crop, mask crop)."""
    ys, xs = np.nonzero(mask)
    H, W = mask.shape
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    h = max(ys.max() - ys.min() + 2 * pad, 90)
    w = max(xs.max() - xs.min() + 2 * pad, 120)
    if w / h > 4 / 3:
        h = int(w * 3 / 4)
    else:
        w = int(h * 4 / 3)
    h, w = min(h, H), min(w, W)
    y0 = int(np.clip(cy - h // 2, 0, H - h)); x0 = int(np.clip(cx - w // 2, 0, W - w))
    c, m = img[y0:y0 + h, x0:x0 + w], mask[y0:y0 + h, x0:x0 + w]
    return (cv2.resize(c, out, interpolation=cv2.INTER_AREA),
            cv2.resize(m.astype(np.uint8), out, interpolation=cv2.INTER_NEAREST).astype(bool))


def concept_gallery(items, pieces, regions, concept, n=4):
    """Up to n pieces of one discovered concept, each from a different image, spread over the validation set."""
    from skimage.segmentation import slic
    from .finder import FINDER_BAND, N_SEGMENTS
    first = {}
    for p in pieces:
        if p["concept"] == concept and p["k"] not in first:
            first[p["k"]] = p
    ks = sorted(first)
    pick = [ks[int(i)] for i in np.linspace(0, len(ks) - 1, min(n, len(ks)))] if ks else []
    crops, masks = [], []
    for k in pick:
        p = first[k]
        iid, img, lab = items[k]
        sp = slic(img, n_segments=N_SEGMENTS, compactness=10, start_label=0)
        R = regions[p["region"]]["R"]
        m = (sp == p["sp"]) & dilate(R, FINDER_BAND) & ~R & (lab != 255)
        if m.any():
            c, mc = crop(img, m)
            crops.append(c); masks.append(mc)
    return np.array(crops, np.uint8), np.array(masks, bool)


def factor_gallery(prepared, factor, cls, n=4):
    """Up to n views of a named factor next to objects of class cls."""
    crops, masks = [], []
    for iid, img, regs in prepared:
        r = next((r for r in regs if r["factor"] == factor and r["cls"] == cls), None)
        if r is None:
            continue
        c, mc = crop(img, r["Fm"] & dilate(r["R"], 40))
        crops.append(c); masks.append(mc)
        if len(crops) == n:
            break
    return np.array(crops, np.uint8), np.array(masks, bool)


def discovered_example(ref_rows, cand_rows, concept, cls, items, regions, tests):
    """The object where removing the concept costs the candidate most relative to the reference, with the edit."""
    d = cand_rows.merge(ref_rows, on=["image", "region", "cls", "concept"], suffixes=("", "_ref"))
    d = d[(d.concept == concept) & (d.cls == cls)]
    if not len(d):
        return None, None
    r = d.assign(gap=d.FR_telea - d.FR_telea_ref).sort_values("gap", ascending=False).iloc[0]
    t = next(t for t in tests if t["region"] == int(r.region) and t["concept"] == concept)
    img = items[t["k"]][1]
    meta = {"image": str(r.image), "cls": int(cls), "p_clean": float(r.p_clean), "p_removed": float(r.p_clean - r.FR_telea),
            "p_clean_ref": float(r.p_clean_ref), "p_removed_ref": float(r.p_clean_ref - r.FR_telea_ref)}
    arrays = {"ex_img": img, "ex_edit": fill_region(img, t["M"], "telea", np.random.default_rng(0)),
              "ex_R": regions[int(r.region)]["R"], "ex_M": t["M"]}
    return meta, arrays


def named_example(example, prepared):
    """Arrays for the named-factor example the audit already chose (record['examples'][0])."""
    for iid, img, regs in prepared:
        if iid == example["image"]:
            r = regs[example["item"]]
            return {"ex_img": img, "ex_edit": r["edits"]["telea"], "ex_R": r["R"], "ex_M": r["Fm"]}
    return None


def worst_disagreement(items, preds, ref_pred):
    """The validation image where candidate and reference labels differ most, plus the typical (median) share."""
    fr = np.array([float((p != r)[lab != 255].mean()) if (lab != 255).any() else 0.0
                   for (_, _, lab), p, r in zip(items, preds, ref_pred)])
    i = int(fr.argmax())
    meta = {"image": str(items[i][0]), "worst": float(fr[i]), "median": float(np.median(fr))}
    arrays = {"agree_img": items[i][1], "agree_ref": np.asarray(ref_pred[i], np.uint8),
              "agree_cand": np.asarray(preds[i], np.uint8), "agree_lab": items[i][2]}
    return meta, arrays


def save(out_dir, name, arrays):
    p = Path(out_dir) / "evidence"
    p.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p / f"{name}.npz", **{k: v for k, v in arrays.items() if v is not None})
    return f"evidence/{name}.npz"
