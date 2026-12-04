"""Run candidates on ADE20K images: clean accuracy, and/or region responses under counterfactual edits.

  python scripts/run_eval.py --phase phase_2_field_pilot --split confirm --mode accuracy --candidates all
  python scripts/run_eval.py --phase phase_2_field_pilot --split reliance300 --mode reliance --candidates b5_ref b5_w8

Outputs (under <phase>/results/):
  accuracy_<split>/<cand>.json        mIoU, per-class IoU, timing, size
  reliance_<split>/<cand>.csv.gz      one row per (image, region, version): mean p(c) and argmax share inside R
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import torch

from swapcheck.data import load_ade, NUM_CLASSES
from swapcheck.models import build_candidate, gmacs, DEVICE
from swapcheck.metrics import confusion, miou
from swapcheck.splits import splits, reliance_subset, SPLIT_SEED
from swapcheck.candidates import CANDIDATES, BY_NAME
from swapcheck.interventions import select_regions, make_edits, qa_edit

BATCH = 8
CANON = 512  # region scores are computed on a fixed 512x512 grid


def jpeg(images, q):
    return [cv2.imdecode(cv2.imencode(".jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)[..., ::-1].copy()
            for im in images]


def image_ids(split, n):
    ids = reliance_subset() if split == "reliance300" else splits()[split]
    return ids[:n] if n else ids


def regions_for(image_id, img, lab):
    """Deterministic regions and edits, identical for every candidate."""
    rng = np.random.default_rng(SPLIT_SEED + int(image_id[-8:]))
    out = []
    for j, (cls, R) in enumerate(select_regions(lab, rng)):
        erng = np.random.default_rng(SPLIT_SEED * 7 + int(image_id[-8:]) * 10 + j)
        edits, obj_m, keep, null_m = make_edits(img, R, lab, cls, erng)
        masks = {"obj": obj_m, "ctx": ~keep, "null": null_m}
        valid = {k: qa_edit(img, e, R, k.split("_")[0], masks[k.split("_")[0]])[0] for k, e in edits.items()}
        out.append((j, cls, R, edits, valid))
    return out


def run_accuracy(seg, spec, ids, outdir):
    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
    q = spec["recipe"].get("jpeg_q")
    t0 = time.time()
    for i in range(0, len(ids), BATCH):
        data = [load_ade(x) for x in ids[i:i + BATCH]]
        ims = [d[0] for d in data]
        preds, _ = seg.predict(jpeg(ims, q) if q else ims)
        for p, (_, lab) in zip(preds, data):
            conf += confusion(p, lab)
    secs = (time.time() - t0) / len(ids)
    m, iou = miou(conf)
    res = {"candidate": spec["name"], "n_images": len(ids), "miou": m, "per_class_iou": np.nan_to_num(iou, nan=-1).tolist(),
           "sec_per_image_batch8": secs, **seg.stats(), "gmacs": gmacs(seg), "input_size": seg.input_size}
    json.dump(res, open(outdir / f"{spec['name']}.json", "w"))
    np.save(outdir / f"{spec['name']}_confusion.npy", conf)
    return res


def _versions(ids, q=None):
    """Stream (context, version index, image) over all images; context holds the image's regions.
    Sham (q set): the source photo is JPEG re-encoded BEFORE the edits are made, so the sham measures
    sensitivity to natural input noise and does not interact with the sharp edges of the edits."""
    for image_id in ids:
        img, lab = load_ade(image_id)
        if q:
            img = jpeg([img], q)[0]
        regs = regions_for(image_id, img, lab)
        if not regs:
            continue
        versions = [("clean", None, img)] + [(name, j, e) for j, _, _, edits, _ in regs for name, e in edits.items()]
        M = np.stack([cv2.resize(R.astype(np.float32), (CANON, CANON), interpolation=cv2.INTER_AREA) for _, _, R, *_ in regs])
        ctx = {"image": image_id, "regs": regs, "versions": versions, "M": M, "scores": {}, "left": len(versions)}
        for k, v in enumerate(versions):
            yield ctx, k, v[2]


def _rows(ctx):
    rows = []
    for j, cls, R, edits, valid in ctx["regs"]:
        for k, (name, rj, _) in enumerate(ctx["versions"]):
            if rj not in (None, j):
                continue
            p, frac = ctx["scores"][k][j]
            rows.append({"image": ctx["image"], "region": j, "cls": cls, "area": int(R.sum()), "version": name,
                         "edit_valid": True if name == "clean" else valid[name], "p": float(p), "frac": float(frac)})
    return rows


def run_reliance(seg, spec, ids, outdir):
    """Region scores for every version, run in fixed batches of BATCH across images (fixed shapes on MPS)."""
    q = spec["recipe"].get("jpeg_q")
    rows, buf = [], []

    def flush(buf):
        ims = [b[2] for b in buf]
        ims += [ims[-1]] * (BATCH - len(ims))  # pad to a fixed batch shape
        lg = seg.logits_canonical(ims, CANON)
        for (ctx, k, _), l in zip(buf, lg):
            cls_t = torch.tensor([c for _, c, *_ in ctx["regs"]], device=DEVICE)
            M = torch.from_numpy(ctx["M"]).to(DEVICE)
            sel = torch.softmax(l, 0)[cls_t]
            hit = (l.argmax(0)[None] == cls_t[:, None, None]).float()
            both = torch.stack([(sel * M).sum((1, 2)), (hit * M).sum((1, 2))], 1) / M.sum((1, 2))[:, None]
            ctx["scores"][k] = {j: v for (j, *_), v in zip(ctx["regs"], both.cpu().numpy())}
            ctx["left"] -= 1
            if ctx["left"] == 0:
                rows.extend(_rows(ctx))

    for item in _versions(ids, q):
        buf.append(item)
        if len(buf) == BATCH:
            flush(buf); buf = []
    if buf:
        flush(buf)
    df = pd.DataFrame(rows)
    df.to_csv(outdir / f"{spec['name']}.csv.gz", index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--split", required=True, choices=["design", "confirm", "reliance300"])
    ap.add_argument("--mode", required=True, choices=["accuracy", "reliance"])
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    names = [c["name"] for c in CANDIDATES] if a.candidates == ["all"] else a.candidates
    ids = image_ids(a.split, a.n)
    outdir = Path(a.phase) / "results" / f"{a.mode}_{a.split}{'_n%d' % a.n if a.n else ''}"
    outdir.mkdir(parents=True, exist_ok=True)
    for name in names:
        done = outdir / (f"{name}.json" if a.mode == "accuracy" else f"{name}.csv.gz")
        if done.exists():
            print("skip", name, flush=True); continue
        spec = BY_NAME[name]
        t = time.time()
        seg = build_candidate(spec)
        if a.mode == "accuracy":
            r = run_accuracy(seg, spec, ids, outdir)
            print(f"{name:12s} mIoU {r['miou']:.2f}  {r['sec_per_image_batch8']:.3f}s/img  {time.time()-t:.0f}s", flush=True)
        else:
            df = run_reliance(seg, spec, ids, outdir)
            print(f"{name:12s} rows {len(df)}  {time.time()-t:.0f}s", flush=True)
        del seg
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
