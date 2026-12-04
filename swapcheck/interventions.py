"""Counterfactual image edits that probe what evidence a model uses for a region R of class c.

obj   remove the object: fill R (dilated) so the class evidence inside it is gone
ctx   remove the context: keep R (dilated by a ring) and destroy everything else
null  matched-region control: apply the obj edit to a same-shape region elsewhere; R untouched
loc   (opt-in, phase 4) remove the local context: a band 0-24 px around R; R and everything farther away untouched
sham  identity edit through the same pipeline

Each edit has two independent fills; a reliance effect counts only if both fills agree.
"""
import numpy as np
import cv2

OBJ_DILATE = 7
CTX_RING = 8
FILLS = {"obj": ("telea", "ringmean"), "ctx": ("flat", "shuffle"), "null": ("telea", "ringmean"), "loc": ("flat", "shuffle")}
LOC_BAND = (0, 24)  # starts at the object boundary: a guard band hides contact cues (phase 4 pilot 2)


def dilate(mask, r):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


def select_regions(label, rng, max_regions=3, min_frac=0.005, max_frac=0.20, ignore=255):
    """Largest connected component per class, area within [min_frac, max_frac] of the image.
    Returns up to max_regions (class, mask) pairs with distinct classes, chosen at random."""
    H, W = label.shape
    cands = []
    for c in np.unique(label):
        if c == ignore:
            continue
        n, cc, st, _ = cv2.connectedComponentsWithStats((label == c).astype(np.uint8), connectivity=8)
        if n <= 1:
            continue
        j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        frac = st[j, cv2.CC_STAT_AREA] / (H * W)
        if min_frac <= frac <= max_frac:
            cands.append((int(c), cc == j))
    rng.shuffle(cands)
    return cands[:max_regions]


def _ring(mask, r=15):
    return dilate(mask, r) & ~mask


def fill_region(img, mask, how, rng):
    out = img.copy()
    if how == "telea":
        return cv2.inpaint(img, mask.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
    if how == "ringmean":
        ring = _ring(mask)
        out[mask] = img[ring].mean(0).astype(np.uint8) if ring.any() else img.mean((0, 1)).astype(np.uint8)
        return out
    raise ValueError(how)


def fill_outside(img, keep, how, rng):
    out = img.copy()
    if how == "flat":
        out[~keep] = np.array([124, 116, 104], np.uint8)  # ImageNet mean colour
        return out
    if how == "shuffle":
        px = img[~keep]
        out[~keep] = px[rng.permutation(len(px))]
        return out
    raise ValueError(how)


def fill_inside(img, band, how, rng):
    """Like fill_outside, but only the given band is replaced."""
    out = img.copy()
    if how == "flat":
        out[band] = np.array([124, 116, 104], np.uint8)
    elif how == "shuffle":
        px = img[band]
        out[band] = px[rng.permutation(len(px))]
    else:
        raise ValueError(how)
    return out


def matched_null_mask(mask, forbid, rng, tries=200):
    """Translate mask to a position that does not overlap `forbid`; None if impossible."""
    ys, xs = np.nonzero(mask)
    H, W = mask.shape
    h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    for _ in range(tries):
        dy = rng.integers(-ys.min(), H - h - ys.min() + 1)
        dx = rng.integers(-xs.min(), W - w - xs.min() + 1)
        m = np.zeros_like(mask)
        m[ys + dy, xs + dx] = True
        if not (m & forbid).any():
            return m
    return None


def local_band(region_mask):
    inner = dilate(region_mask, LOC_BAND[0]) if LOC_BAND[0] > 0 else region_mask
    return dilate(region_mask, LOC_BAND[1]) & ~inner


def make_edits(img, region_mask, label, cls, rng, local=False):
    """All edits for one region. Returns dict name -> image, plus the null mask (or None).
    local=True adds the local-context edits (phase 4 onwards); phases 2-3 ran without them."""
    obj_m = dilate(region_mask, OBJ_DILATE)
    keep = dilate(region_mask, CTX_RING)
    edits = {}
    for f in FILLS["obj"]:
        edits[f"obj_{f}"] = fill_region(img, obj_m, f, rng)
    for f in FILLS["ctx"]:
        edits[f"ctx_{f}"] = fill_outside(img, keep, f, rng)
    forbid = dilate(region_mask, 2 * OBJ_DILATE) | dilate(label == cls, OBJ_DILATE)
    null_m = matched_null_mask(obj_m, forbid, rng)
    if null_m is not None:
        for f in FILLS["null"]:
            edits[f"null_{f}"] = fill_region(img, null_m, f, rng)
    if local:
        band = local_band(region_mask)
        for f in FILLS["loc"]:
            edits[f"loc_{f}"] = fill_inside(img, band, f, rng)
    return edits, obj_m, keep, null_m


# ---------- edit QA: an edit counts only if it changed what it should and nothing else ----------

def qa_edit(img, edited, region_mask, kind, edit_mask, min_change=10.0):
    """Returns (ok, reason). kind in obj/ctx/null; edit_mask = the pixels the edit was allowed to touch."""
    diff = np.abs(edited.astype(np.int16) - img.astype(np.int16)).sum(-1)
    outside = ~edit_mask
    if diff[outside].max() > 0:
        return False, "pixels changed outside the edit mask"
    if kind == "obj":
        if diff[region_mask].mean() < min_change:
            return False, "object region barely changed"
    elif kind == "ctx":
        if diff[region_mask].max() > 0:
            return False, "kept region was modified"
        if diff[edit_mask].mean() < min_change:
            return False, "context barely changed"
    elif kind in ("null", "loc"):
        if diff[region_mask].max() > 0:
            return False, f"{kind} edit touched the target region"
        if diff[edit_mask].mean() < min_change:
            return False, f"{kind} region barely changed"
    return True, "ok"
