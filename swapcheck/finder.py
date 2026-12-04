"""ShortcutFinder: discover the context factors a candidate newly relies on, without anyone naming them.

1. Mine    split the context band around every object region (0-FINDER_BAND px, object excluded) into SLIC
           superpixels; keep pieces of at least MIN_PIECE pixels.
2. Cluster describe each piece by its colour (CIELAB mean and spread), its texture (gradient energy) and the
           ground-truth class it belongs to; k-means over all pieces of the validation set gives K concepts.
3. Test    for each (object region, concept present in its band): remove every piece of that concept in the
           image (object pixels never touched) with two fills, and record the drop in p(object class) for the
           reference and the candidate (the validated edit of phase 4; the edit reaches the object boundary).
4. Rank    per (concept, class) cell: candidate-minus-reference drop with an image-cluster bootstrap CI;
           cells ranked by the smaller of the two fills' lower bounds. A cell above `delta` in both fills is a
           discovered shortcut.

Everything is computed from the team's validation images and the two models; nothing is named in advance.
"""
import numpy as np
import cv2
from skimage.segmentation import slic

from .interventions import select_regions, fill_region, dilate
from .metrics import cluster_bootstrap
from .factors import jpeg444, FILLS

FINDER_BAND = 40
MIN_PIECE = 30
N_SEGMENTS = 400


def piece_features(img, piece, lab_map):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    px = lab[piece]
    cls = np.bincount(lab_map[piece], minlength=256).argmax()
    return np.concatenate([px.mean(0), px.std(0), [grad[piece].mean()]]), int(cls)


def mine(items, ignore=255, max_regions=6, seed=0, skip_target=()):
    """Pieces of context around every object region. Returns (pieces, regions)."""
    pieces, regions = [], []
    for k, (iid, img, lab) in enumerate(items):
        rng = np.random.default_rng(seed * 1_000_003 + k)
        sp = slic(img, n_segments=N_SEGMENTS, compactness=10, start_label=0)
        objs = select_regions(lab, rng, max_regions=max_regions, min_frac=0.002, max_frac=0.30, ignore=ignore)
        for cls, R in objs:
            if cls in skip_target:
                continue
            band = dilate(R, FINDER_BAND) & ~R
            regions.append({"image": iid, "k": k, "cls": int(cls), "R": R})
            for s in np.unique(sp[band]):
                piece = (sp == s) & band & (lab != ignore)
                if piece.sum() < MIN_PIECE:
                    continue
                f, pcls = piece_features(img, piece, lab)
                pieces.append({"image": iid, "k": k, "region": len(regions) - 1, "sp": int(s), "feat": f, "piece_cls": pcls})
    return pieces, regions


def cluster(pieces, K=24, seed=0):
    from sklearn.cluster import KMeans
    X = np.stack([p["feat"] for p in pieces])
    cls = np.array([p["piece_cls"] for p in pieces])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    onehot = np.stack([(cls == c).astype(float) for c in np.unique(cls)], 1) * 2.0   # same-class pieces cluster together
    km = KMeans(K, n_init=5, random_state=seed).fit(np.concatenate([Z, onehot], 1))
    for p, lbl in zip(pieces, km.labels_):
        p["concept"] = int(lbl)
    return km


def build_tests(items, pieces, regions, min_px=50):
    """Per region and concept present in its band: the mask of ALL pieces of that concept in the image (the
    concept is removed wherever it appears, not only next to this object), and the two edits."""
    by_img = {}
    for p in pieces:
        by_img.setdefault(p["k"], []).append(p)
    sps = {}
    tests = []
    for ri, r in enumerate(regions):
        k = r["k"]; iid, img, lab = items[k]
        if k not in sps:
            sps[k] = slic(img, n_segments=N_SEGMENTS, compactness=10, start_label=0)
        sp = sps[k]
        here = [p for p in by_img.get(k, []) if p["region"] == ri]
        for c in sorted({p["concept"] for p in here}):
            sp_ids = {p["sp"] for p in by_img[k] if p["concept"] == c}
            M = np.isin(sp, list(sp_ids)) & ~r["R"]
            if M.sum() < min_px:
                continue
            tests.append({"region": ri, "image": iid, "k": k, "cls": r["cls"], "concept": c, "M": M})
    return tests


def run(model, items, regions, tests, sham=False):
    import pandas as pd
    rows = []
    by_k = {}
    for t in tests:
        by_k.setdefault(t["k"], []).append(t)
    for k, ts in by_k.items():
        iid, img, lab = items[k]
        src = jpeg444(img) if sham else img
        rids = sorted({t["region"] for t in ts})
        ims = [src] + [fill_region(src, t["M"], h, np.random.default_rng(j)) for j, t in enumerate(ts) for h in FILLS]
        classes = sorted({regions[r]["cls"] for r in rids})
        p = model.probs(ims, classes)
        for j, t in enumerate(ts):
            R = regions[t["region"]]["R"]; ci = classes.index(t["cls"])
            pc = float(p[0, ci][R].mean())
            row = {"image": iid, "region": t["region"], "cls": t["cls"], "concept": t["concept"], "p_clean": pc}
            for h_i, h in enumerate(FILLS):
                row[f"FR_{h}"] = pc - float(p[1 + 2 * j + h_i, ci][R].mean())
            rows.append(row)
    return pd.DataFrame(rows)


def rank(ref_rows, cand_rows, min_regions=15, n_boot=1000):
    import pandas as pd
    d = cand_rows.merge(ref_rows, on=["image", "region", "cls", "concept"], suffixes=("", "_ref"))
    out = []
    for (c, cls), g in d.groupby(["concept", "cls"]):
        if len(g) < min_regions:
            continue
        r = {"concept": int(c), "cls": int(cls), "n": int(len(g))}
        for h in FILLS:
            est, lo, hi = cluster_bootstrap(g[f"FR_{h}"] - g[f"FR_{h}_ref"], g.image, n_boot=n_boot)
            r.update({f"est_{h}": est, f"lo_{h}": lo, f"hi_{h}": hi})
        r["score"] = min(r[f"lo_{h}"] for h in FILLS)
        out.append(r)
    return pd.DataFrame(out).sort_values("score", ascending=False).reset_index(drop=True) if out else pd.DataFrame()


def concept_summary(pieces, items):
    """Mean colour (RGB) and dominant ground-truth class per concept, for reports and for matching to truth."""
    import pandas as pd
    rows = []
    for c in sorted({p["concept"] for p in pieces}):
        ps = [p for p in pieces if p["concept"] == c]
        lab = np.mean([p["feat"][:3] for p in ps], 0).astype(np.uint8).reshape(1, 1, 3)
        rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)[0, 0].tolist()
        rows.append({"concept": c, "n_pieces": len(ps), "rgb": rgb, "piece_class": int(np.bincount([p["piece_cls"] for p in ps]).argmax())})
    return pd.DataFrame(rows)


class ConceptModel:
    """The fitted concept space plus the concepts flagged as shortcuts. `mask(img, label)` returns the pixels of
    flagged concepts in a new image (used by Counterfactual Distillation's 'discovered' edits)."""

    def __init__(self, km, pieces, flagged):
        X = np.stack([p["feat"] for p in pieces])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.classes = np.unique([p["piece_cls"] for p in pieces])
        self.km, self.flagged = km, set(int(c) for c in flagged)

    def predict(self, feats, piece_cls):
        Z = (np.asarray(feats) - self.mu) / self.sd
        onehot = np.stack([(np.asarray(piece_cls) == c).astype(float) for c in self.classes], 1) * 2.0
        return self.km.predict(np.concatenate([Z, onehot], 1))

    def mask(self, img, label, ignore=255):
        if not self.flagged:
            return None
        sp = slic(img, n_segments=N_SEGMENTS, compactness=10, start_label=0)
        objs = select_regions(label, np.random.default_rng(0), max_regions=6, min_frac=0.002, max_frac=0.30, ignore=ignore)
        band = np.zeros(label.shape, bool)
        for cls, R in objs:
            band |= dilate(R, FINDER_BAND) & ~R
        ids, feats, pcls = [], [], []
        for s in np.unique(sp[band]):
            piece = (sp == s) & band & (label != ignore)
            if piece.sum() < MIN_PIECE:
                continue
            f, c = piece_features(img, piece, label)
            ids.append(s); feats.append(f); pcls.append(c)
        if not ids:
            return None
        hit = [s for s, c in zip(ids, self.predict(feats, pcls)) if int(c) in self.flagged]
        return np.isin(sp, hit) if hit else None


def run_many(models, items, regions, tests, sham_of=None, log=None, free_every=5):
    """Same measurements as run(), for several models at once: every image's edits are computed one time and
    shared by all models (identical results, about 10x faster than calling run() per model).
    models: {name: model}; sham_of: name of the model that also gets the sham (JPEG-95 4:4:4) run, as name + '_SHAM'."""
    import pandas as pd
    rows = {n: [] for n in models}
    if sham_of:
        rows[sham_of + "_SHAM"] = []
    by_k = {}
    for t in tests:
        by_k.setdefault(t["k"], []).append(t)
    for n_done, (k, ts) in enumerate(by_k.items(), 1):
        if n_done % free_every == 0:
            import gc, torch
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        if log and n_done % 10 == 0:
            log(f"  run_many: {n_done}/{len(by_k)} images")
        iid, img, lab = items[k]
        rids = sorted({t["region"] for t in ts})
        classes = sorted({regions[r]["cls"] for r in rids})
        variants = {"": img}
        if sham_of:
            variants["_SHAM"] = jpeg444(img)
        for suffix, src in variants.items():
            ims = [src] + [fill_region(src, t["M"], h, np.random.default_rng(j)) for j, t in enumerate(ts) for h in FILLS]
            targets = models.items() if suffix == "" else [(sham_of + suffix, models[sham_of])]
            for name, model in targets:
                p = model.probs(ims, classes)
                for j, t in enumerate(ts):
                    R = regions[t["region"]]["R"]; ci = classes.index(t["cls"])
                    pc = float(p[0, ci][R].mean())
                    row = {"image": iid, "region": t["region"], "cls": t["cls"], "concept": t["concept"], "p_clean": pc}
                    for h_i, h in enumerate(FILLS):
                        row[f"FR_{h}"] = pc - float(p[1 + 2 * j + h_i, ci][R].mean())
                    rows[name].append(row)
    return {n: pd.DataFrame(r) for n, r in rows.items()}


class NumpyConcepts:
    """ConceptModel without scikit-learn (nearest k-means centre in numpy), so it can run inside PyTorch training
    on macOS without loading a second OpenMP runtime (issue I14). Same assignments as KMeans.predict."""

    def __init__(self, path):
        z = np.load(path)
        self.mu, self.sd, self.classes, self.centers = z["mu"], z["sd"], z["classes"], z["centers"]
        self.flagged = set(int(c) for c in z["flagged"])

    @staticmethod
    def export(concept_model, path):
        np.savez(path, mu=concept_model.mu, sd=concept_model.sd, classes=concept_model.classes,
                 centers=concept_model.km.cluster_centers_, flagged=np.array(sorted(concept_model.flagged), int))

    def predict(self, feats, piece_cls):
        Z = (np.asarray(feats) - self.mu) / self.sd
        onehot = np.stack([(np.asarray(piece_cls) == c).astype(float) for c in self.classes], 1) * 2.0
        X = np.concatenate([Z, onehot], 1)
        return ((X[:, None, :] - self.centers[None]) ** 2).sum(-1).argmin(1)

    mask = ConceptModel.mask
