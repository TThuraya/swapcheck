"""Train one lab segmenter (SegFormer, ImageNet-pretrained MiT encoder) on a lab training set.

  python lab/train_lab_model.py --name b0_corr_s0 --arch b0 --train corr_train --val corr_val --seed 0

Classes are the Milestone 1 ontology (0-6); class 0 (background) is ignored in the loss and in mIoU.
Saves data/lab_models/<name>/ (weights + config) and train_log.json.
"""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mps_patch  # noqa: F401  (PyTorch 2.9 MPS backward workaround; forward unchanged)

ROOT = Path(__file__).resolve().parents[1]
import os
DATA = ROOT / "data" / os.environ.get("LAB_DATA", "lab")
OUT = ROOT / "data" / "lab_models"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
ENCODERS = {"b0": ("nvidia/mit-b0", "80983a413c30d36a39c20203974ae7807835e2b4"),
            "b1": ("nvidia/mit-b1", "13ddceec4e8bdf401e7cd7acf5aebc526222518c"),
            "b2": ("nvidia/mit-b2", "3bb39e8739149c3777d0325349b2a6c32c6413db")}
NUM_CLASSES, IGNORE = 7, 255
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CLASSES = ["background", "floor", "structure", "goods", "cart", "person", "forklift"]


def load_split(name, frames=None):
    rgb = sorted((DATA / name / "rgb").glob("*.png"))
    if frames is not None:
        rgb = [p for p in rgb if p.stem in frames]
    ims = np.stack([cv2.imread(str(p))[..., ::-1] for p in rgb])
    ms = np.stack([cv2.imread(str(DATA / name / "masks" / p.name), cv2.IMREAD_UNCHANGED) for p in rgb]).astype(np.int64)
    ms[ms == 0] = IGNORE
    return ims, ms, [p.stem for p in rgb]


def to_input(ims):
    x = torch.from_numpy(np.ascontiguousarray(ims)).permute(0, 3, 1, 2).float() / 255.0
    return ((x - MEAN) / STD).to(DEVICE)


def logits_full(model, ims):
    """Logits at frame resolution (H x W)."""
    lg = model(pixel_values=to_input(ims)).logits
    return F.interpolate(lg, size=ims.shape[1:3], mode="bilinear", align_corners=False)


def build(arch, seed):
    torch.manual_seed(seed)
    enc, rev = ENCODERS[arch]
    m = SegformerForSemanticSegmentation.from_pretrained(enc, revision=rev, num_labels=NUM_CLASSES,
                                                         id2label=dict(enumerate(CLASSES)),
                                                         label2id={c: i for i, c in enumerate(CLASSES)})
    return m.to(DEVICE)


@torch.no_grad()
def predict(model, ims, batch=16):
    model.eval()
    out = []
    for i in range(0, len(ims), batch):
        out.append(logits_full(model, ims[i:i + batch]).argmax(1).cpu().numpy())
    return np.concatenate(out)


def miou(pred, lab):
    k = lab != IGNORE
    conf = np.bincount(NUM_CLASSES * lab[k] + pred[k], minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
    inter = np.diag(conf).astype(float); union = conf.sum(0) + conf.sum(1) - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)[1:]
    return float(np.nanmean(iou) * 100), [float(x) for x in iou]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--arch", required=True)
    ap.add_argument("--train", required=True); ap.add_argument("--val", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--lr", type=float, default=1e-4)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed)
    out = OUT / a.name
    if (out / "train_log.json").exists():
        print("exists", a.name); return
    tr_x, tr_y, _ = load_split(a.train)
    va_x, va_y, _ = load_split(a.val)
    model = build(a.arch, a.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * (len(tr_x) // a.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (1 - s / steps) ** 0.9)
    rng = np.random.default_rng(a.seed)
    log, t0, step = [], time.time(), 0
    for ep in range(a.epochs):
        model.train()
        order = rng.permutation(len(tr_x))
        losses = []
        for i in range(0, len(order) - a.batch + 1, a.batch):
            idx = order[i:i + a.batch]
            x, y = tr_x[idx], tr_y[idx]
            flip = rng.random(len(idx)) < 0.5
            x = np.where(flip[:, None, None, None], x[:, :, ::-1], x)
            y = np.where(flip[:, None, None], y[:, :, ::-1], y)
            lg = logits_full(model, x)
            loss = F.cross_entropy(lg, torch.from_numpy(np.ascontiguousarray(y)).to(DEVICE), ignore_index=IGNORE)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1
            losses.append(loss.item())
        m, iou = miou(predict(model, va_x), va_y)
        log.append({"epoch": ep, "loss": float(np.mean(losses)), "val_miou": m, "val_iou": iou, "sec": time.time() - t0})
        print(f"{a.name} ep{ep} loss {np.mean(losses):.3f} val mIoU {m:.1f} cart IoU {iou[3]*100:.1f}  {time.time()-t0:.0f}s", flush=True)
    model.save_pretrained(out)
    json.dump({"args": vars(a), "encoder": ENCODERS[a.arch], "log": log}, open(out / "train_log.json", "w"), indent=2)


if __name__ == "__main__":
    main()
