"""Phase 3: accuracy of every candidate and reference on clean and corrupted images.

  python scripts/run_shift.py --phase phase_3_field_prediction --split shift600 --candidates all
  python scripts/run_shift.py --phase phase_3_field_prediction --split design --n 60 --candidates b5_ref b5_p30   # pilot

Writes <phase>/results/shift_<split>/<cand>.json: per condition mIoU, per-class IoU and the confusion matrix path.
shift600 reads the cached corrupted PNGs (scripts/make_corruptions.py); the design pilot corrupts on the fly.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import cv2
import torch

from swapcheck.data import load_ade, NUM_CLASSES
from swapcheck.models import build_candidate
from swapcheck.metrics import confusion, miou
from swapcheck.splits import splits, shift_subset
from swapcheck.candidates import CANDIDATES, BY_NAME
from swapcheck.corruptions import CORRUPTIONS, corrupt

CACHE = Path("data/cache/shift600")
BATCH = 8


def load_condition(image_id, cond, split):
    img, lab = load_ade(image_id)
    if cond == "clean":
        return img, lab
    if split == "shift600":
        return cv2.imread(str(CACHE / cond / f"{image_id}.png"))[..., ::-1].copy(), lab
    return corrupt(img, cond, image_id), lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--split", required=True, choices=["shift600", "design"])
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    names = [c["name"] for c in CANDIDATES if c["kind"] != "sham"] if a.candidates == ["all"] else a.candidates
    ids = shift_subset() if a.split == "shift600" else splits()["design"]
    ids = ids[: a.n] if a.n else ids
    out = Path(a.phase) / "results" / f"shift_{a.split}{'_n%d' % a.n if a.n else ''}"
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        if (out / f"{name}.json").exists():
            print("skip", name, flush=True); continue
        t = time.time()
        seg = build_candidate(BY_NAME[name])
        res = {"candidate": name, "n_images": len(ids), "conditions": {}}
        for cond in ["clean"] + CORRUPTIONS:
            conf = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
            for i in range(0, len(ids), BATCH):
                data = [load_condition(x, cond, a.split) for x in ids[i:i + BATCH]]
                preds, _ = seg.predict([d[0] for d in data])
                for p, (_, lab) in zip(preds, data):
                    conf += confusion(p, lab)
            m, iou = miou(conf)
            np.save(out / f"{name}__{cond}.npy", conf)
            res["conditions"][cond] = {"miou": m, "per_class_iou": np.nan_to_num(iou, nan=-1).tolist()}
        json.dump(res, open(out / f"{name}.json", "w"))
        print(f"{name:12s} " + " ".join(f"{c}={v['miou']:.1f}" for c, v in res["conditions"].items()) + f"  {time.time()-t:.0f}s", flush=True)
        del seg
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
