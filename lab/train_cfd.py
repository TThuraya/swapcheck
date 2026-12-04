"""Counterfactual Distillation: train a small student that reacts to edits the way the reference (teacher) does.

  python lab/train_cfd.py --name cfd_b0_named_s1 --arch b0 --train corrABC_train --val corrABC_val \
      --teacher zoo3_b2_decor_train_s1 --edits named --seed 1

Loss per batch
  CE(student(x), y)                                  supervised, as in plain training
+ alpha * KL(teacher(x) || student(x))               ordinary distillation on the clean image
+ beta  * KL(teacher(e) || student(e))               counterfactual distillation: e is x with one factor removed
+ gamma * (drop_student - drop_teacher)^2            reliance matching: the drop in p(class) over the affected object

Edit sources (--edits)
  none        alpha only (plain distillation baseline); beta = gamma = 0
  generic     remove a random object or the 24 px band around it (phase 2-4 edits)
  named       remove a named nuisance factor found by colour rule (factors.RULES / IMG_RULES)
  discovered  remove a context concept ShortcutFinder flagged (fitted concept model in --concepts)
Edits reach the object boundary and use Telea or ring-mean fills, chosen at random per image.

Phase 11 options (repair an existing model; ablations)
  --init <model>    start from a trained model (the candidate being repaired) instead of the ImageNet encoder
  --anchor init     the clean-image distillation term matches the frozen --init model (keeps its in-distribution
                    behaviour) instead of the teacher; the counterfactual terms still match the teacher
  --aug_only        baseline without a teacher: CE on the clean image + CE on the edited image (labels unchanged,
                    edits only touch context pixels); alpha, beta and gamma are unused
Discovered-concept masks are deterministic per (image, flip), so they are computed once and cached across epochs.
"""
import argparse, json, pickle, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mps_patch  # noqa: F401
from train_lab_model import load_split, build, to_input, logits_full, predict, miou, OUT, DEVICE, IGNORE
from transformers import SegformerForSemanticSegmentation
from swapcheck.interventions import fill_region, dilate, select_regions, local_band
from swapcheck import factors as FAC

NAMED = [{"name": "magenta marking", "rule": "magenta", "on_class": 1},
         {"name": "cyan panel", "rule": "cyan", "on_class": 2},
         {"name": "lime bollard", "rule": "lime", "on_class": 2}]


class CachedConcepts:
    """Memoises concepts.mask per (training index, flipped); the mask is a deterministic function of the image."""
    def __init__(self, concepts):
        self.c, self.cache, self.key = concepts, {}, None

    def mask(self, img, label):
        if self.key not in self.cache:
            m = self.c.mask(img, label)
            self.cache[self.key] = None if m is None else np.packbits(m)
        m = self.cache[self.key]
        return None if m is None else np.unpackbits(m)[:img.shape[0] * img.shape[1]].reshape(img.shape[:2]).astype(bool)


def edit(img, lab, mode, rng, concepts=None):
    """One counterfactual edit of a training image. Returns (edited image, affected object mask or None)."""
    labv = np.where(lab == IGNORE, 255, lab).astype(np.uint8)
    regs = select_regions(labv, rng, max_regions=4, min_frac=0.002, max_frac=0.30)
    regs = [(c, R) for c, R in regs if c not in (1, 2)]   # objects, not floor/structure
    how = rng.choice(["telea", "ringmean"])
    if mode == "generic" and regs:
        c, R = regs[rng.integers(len(regs))]
        if rng.random() < 0.5:
            return fill_region(img, dilate(R, 7), how, rng), None          # object removed: nothing to match on R
        return FAC.fill_region(img, local_band(R), how, rng), R           # local context removed
    if mode == "named":
        masks = [m for m in (FAC.factor_mask(img, labv, f) for f in NAMED) if m is not None]
        if masks:
            M = masks[rng.integers(len(masks))]
            near = [R for c, R in regs if (dilate(R, 40) & M).any()]
            return fill_region(img, M & ~np.any(np.stack([R for _, R in regs]), 0) if regs else M, how, rng), (near[0] if near else None)
    if mode == "discovered" and concepts is not None:
        M = concepts.mask(img, labv)
        if M is not None and M.sum() >= 50:
            near = [R for c, R in regs if (dilate(R, 40) & M).any()]
            keep = np.any(np.stack([R for _, R in regs]), 0) if regs else np.zeros_like(M)
            return fill_region(img, M & ~keep, how, rng), (near[0] if near else None)
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--arch", required=True)
    ap.add_argument("--train", required=True); ap.add_argument("--val", required=True)
    ap.add_argument("--teacher", required=True); ap.add_argument("--edits", default="none",
                    choices=["none", "generic", "named", "discovered"])
    ap.add_argument("--concepts"); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--alpha", type=float, default=0.5); ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--init"); ap.add_argument("--anchor", default="teacher", choices=["teacher", "init"])
    ap.add_argument("--aug_only", action="store_true")
    a = ap.parse_args()
    out = OUT / a.name
    if (out / "train_log.json").exists():
        print("exists", a.name); return
    random.seed(a.seed); np.random.seed(a.seed)
    tr_x, tr_y, _ = load_split(a.train); va_x, va_y, _ = load_split(a.val)
    teacher = SegformerForSemanticSegmentation.from_pretrained(OUT / a.teacher).eval().to(DEVICE)
    for p in teacher.parameters():
        p.requires_grad_(False)
    if a.init:
        torch.manual_seed(a.seed)
        student = SegformerForSemanticSegmentation.from_pretrained(OUT / a.init).to(DEVICE)
    else:
        student = build(a.arch, a.seed)
    anchor = teacher
    if a.anchor == "init":
        anchor = SegformerForSemanticSegmentation.from_pretrained(OUT / a.init).eval().to(DEVICE)
        for p in anchor.parameters():
            p.requires_grad_(False)
    if a.concepts and a.concepts.endswith(".npz"):
        from swapcheck.finder import NumpyConcepts
        concepts = NumpyConcepts(a.concepts)   # no scikit-learn inside training (issue I14)
    else:
        concepts = pickle.load(open(a.concepts, "rb")) if a.concepts else None
    if concepts is not None:
        concepts = CachedConcepts(concepts)
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * (len(tr_x) // a.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (1 - s / steps) ** 0.9)
    rng = np.random.default_rng(a.seed)
    log, t0 = [], time.time()
    use_cf = a.edits != "none"
    for ep in range(a.epochs):
        student.train()
        order = rng.permutation(len(tr_x)); parts = {"ce": [], "kd": [], "cf": [], "rm": [], "n_edit": 0}
        for i in range(0, len(order) - a.batch + 1, a.batch):
            idx = order[i:i + a.batch]
            x, y = tr_x[idx].copy(), tr_y[idx].copy()
            flip = rng.random(len(idx)) < 0.5
            x[flip] = x[flip][:, :, ::-1]; y[flip] = y[flip][:, :, ::-1]
            ys = torch.from_numpy(np.ascontiguousarray(y)).to(DEVICE)
            ls = logits_full(student, x)
            ce = F.cross_entropy(ls, ys, ignore_index=IGNORE)
            if a.aug_only:
                kd = torch.zeros((), device=DEVICE); loss = ce
            else:
                with torch.no_grad():
                    lt = logits_full(teacher, x)
                    la = lt if anchor is teacher else logits_full(anchor, x)
                kd = F.kl_div(F.log_softmax(ls, 1), F.softmax(la, 1), reduction="batchmean") / (x.shape[1] * x.shape[2])
                loss = ce + a.alpha * kd
            if use_cf:
                eds, objs, src = [], [], []
                for j in range(len(idx)):
                    if concepts is not None:
                        concepts.key = (int(idx[j]), bool(flip[j]))
                    e, R = edit(x[j], y[j], a.edits, rng, concepts)
                    if e is not None:
                        eds.append(e); objs.append(R); src.append(j)
                if eds and a.aug_only:
                    ce_e = F.cross_entropy(logits_full(student, np.stack(eds)),
                                           torch.from_numpy(np.ascontiguousarray(y[src])).to(DEVICE), ignore_index=IGNORE)
                    loss = loss + ce_e
                    parts["cf"].append(float(ce_e)); parts["n_edit"] += len(eds)
                elif eds:
                    le = logits_full(student, np.stack(eds))
                    with torch.no_grad():
                        lte = logits_full(teacher, np.stack(eds))
                    cf = F.kl_div(F.log_softmax(le, 1), F.softmax(lte, 1), reduction="batchmean") / (x.shape[1] * x.shape[2])
                    rm = torch.zeros((), device=DEVICE)
                    nr = 0
                    for k, (j, R) in enumerate(zip(src, objs)):
                        if R is None:
                            continue
                        Rt = torch.from_numpy(R).to(DEVICE)
                        c = int(np.bincount(y[j][R][y[j][R] != IGNORE], minlength=7).argmax()) if (y[j][R] != IGNORE).any() else None
                        if c is None:
                            continue
                        ds = F.softmax(ls[j], 0)[c][Rt].mean() - F.softmax(le[k], 0)[c][Rt].mean()
                        dt = F.softmax(lt[j], 0)[c][Rt].mean() - F.softmax(lte[k], 0)[c][Rt].mean()
                        rm = rm + (ds - dt) ** 2; nr += 1
                    if nr:
                        rm = rm / nr
                    loss = loss + a.beta * cf + a.gamma * rm
                    parts["cf"].append(float(cf)); parts["rm"].append(float(rm)); parts["n_edit"] += len(eds)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            parts["ce"].append(float(ce)); parts["kd"].append(float(kd))
        m, iou = miou(predict(student, va_x), va_y)
        log.append({"epoch": ep, **{k: (float(np.mean(v)) if isinstance(v, list) and v else v) for k, v in parts.items()},
                    "val_miou": m, "val_iou": iou, "sec": time.time() - t0})
        print(f"{a.name} ep{ep} ce {np.mean(parts['ce']):.3f} cf {np.mean(parts['cf']) if parts['cf'] else 0:.4f} "
              f"rm {np.mean(parts['rm']) if parts['rm'] else 0:.4f} edits {parts['n_edit']} val mIoU {m:.1f}  {time.time()-t0:.0f}s", flush=True)
    student.save_pretrained(out)
    json.dump({"args": vars(a), "log": log}, open(out / "train_log.json", "w"), indent=2)


if __name__ == "__main__":
    main()
