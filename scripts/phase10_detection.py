"""Phase 10 (M10a/M10b): per-model cart detection against camera-to-cart distance, at the home site (floor
marking present) and a new site (marking removed by the simulator, same pose).

  PYTHONPATH=. python scripts/phase10_detection.py                       # clean images
  PYTHONPATH=. python scripts/phase10_detection.py --blur-dir <dir> --tag blur4   # images blurred by MATLAB (M10b)

A frame detects the cart if at least `det_recall` of the true cart pixels are labelled cart.
Writes phase_10_mechanical/results/detection_<tag>.csv.
"""
import argparse, json, math
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from swapcheck.audit import LabModel, _free

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/lab3/test_cf"
OUT = ROOT / "phase_10_mechanical/results"
CART, CAM_FORWARD = 4, 0.2
MODELS = [
    {"id": "REF", "base": "zoo3_b2_decor_train_s1", "label": "B2 reference", "gmacs": 16.939},
    {"id": "Z10", "base": "zoo3_b2_decor_train_s2", "label": "B2 benign (seed 2)", "gmacs": 16.939},
    {"id": "Z07", "base": "zoo3_b0_decor_train_s1", "label": "B0 benign", "gmacs": 2.069},
    {"id": "S1", "base": "zoo3_b0_corrABC_train_s1", "label": "B0 shortcut", "gmacs": 2.069},
    {"id": "Z06", "base": "zoo3_b0_corrABC_train_s1", "recipe": {"w_bits": 4, "w_group": 32}, "label": "B0 shortcut, int4", "gmacs": 2.069},
    {"id": "S5", "base": "cfd_S5_cf_found", "label": "B0 repaired (CFD)", "gmacs": 2.069},
]


def scenes():
    """Scenes with a cart: (scene id, distance m, bearing rad)."""
    rows = {}
    for line in open(DATA / "metadata.jsonl"):
        m = json.loads(line)
        sid = m["frame"].split("_")[0]
        if sid in rows or m["plan"].get("cart") is None:
            continue
        x, y, yaw = m["robot"]
        cx, cy = x + CAM_FORWARD * math.cos(yaw), y + CAM_FORWARD * math.sin(yaw)
        ox, oy, _ = m["plan"]["cart"]
        rows[sid] = (math.hypot(ox - cx, oy - cy), math.atan2(oy - cy, ox - cx) - yaw)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blur-dir", default=None, help="folder with <scene>_full.png and <scene>_no_A.png (blurred)")
    ap.add_argument("--tag", default="clean")
    ap.add_argument("--det-recall", type=float, default=0.5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    src = Path(a.blur_dir) if a.blur_dir else DATA / "rgb"
    sc = scenes()
    items = []
    for sid, (d, b) in sorted(sc.items()):
        lab = cv2.imread(str(DATA / "masks" / f"{sid}_full.png"), cv2.IMREAD_UNCHANGED)
        R = lab == CART
        if R.sum() < 30:
            continue
        ims = [cv2.imread(str(src / f"{sid}_{v}.png"))[..., ::-1].copy() for v in ("full", "no_A")]
        items.append((sid, d, b, R, ims))
    print(len(items), "scenes with a visible cart; images from", src, flush=True)
    rows = []
    for spec in MODELS:
        m = LabModel(spec)
        for i in range(0, len(items), 16):
            chunk = items[i:i + 16]
            preds = m.argmax([im for it in chunk for im in it[4]])
            for j, (sid, d, b, R, _) in enumerate(chunk):
                rec = [float((np.asarray(preds[2 * j + k]) == CART)[R].mean()) for k in (0, 1)]
                rows.append({"model": spec["id"], "label": spec["label"], "gmacs": spec["gmacs"], "scene": sid,
                             "dist_m": round(d, 4), "bearing_rad": round(b, 4), "cart_px": int(R.sum()),
                             "recall_home": rec[0], "recall_new": rec[1],
                             "det_home": int(rec[0] >= a.det_recall), "det_new": int(rec[1] >= a.det_recall)})
        df = pd.DataFrame([r for r in rows if r["model"] == spec["id"]])
        print(f"{spec['id']:4s} detection home {df.det_home.mean():.3f}  new {df.det_new.mean():.3f}", flush=True)
        del m; _free()
    pd.DataFrame(rows).to_csv(OUT / f"detection_{a.tag}.csv", index=False)


if __name__ == "__main__":
    main()
