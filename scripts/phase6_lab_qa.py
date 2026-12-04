"""Lab v3 QA: identical pose across the seven renders of every test scene, nothing changes outside each removed
item's neighbourhood, and contact sheets of training and counterfactual scenes."""
import json
from pathlib import Path
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from swapcheck import plotstyle as ps
from swapcheck.provenance import save_figure

ps.apply()
root = Path("data/lab3"); OUT = Path("phase_6_lab_v3")
CM = ListedColormap(["#000000", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"])
rd = lambda p: cv2.imread(str(p))[..., ::-1].astype(int)
meta = [json.loads(l) for l in open(root / "test_cf/metadata.jsonl")]
scenes = sorted({m["frame"].split("_")[0] for m in meta})
pose_ok = sum(len({tuple(m["robot_pose_read"]) for m in meta if m["frame"].startswith(s)}) == 1 for s in scenes)
outside = {}
OBJ = {"no_cart": 4, "no_person": 5, "no_forklift": 6}
for s in scenes:
    full = rd(root / f"test_cf/rgb/{s}_full.png"); lab = cv2.imread(str(root / f"test_cf/masks/{s}_full.png"), cv2.IMREAD_UNCHANGED)
    for v, c in OBJ.items():
        diff = np.abs(full - rd(root / f"test_cf/rgb/{s}_{v}.png")).sum(-1) > 0
        allowed = cv2.dilate((lab == c).astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool)
        outside.setdefault(v, []).append(int((diff & ~allowed).sum()))
rep = {"scenes": len(scenes), "pose_identical": pose_ok,
       "outside_changed_px": {v: {"max": max(x), "p99": float(np.percentile(x, 99)), "scenes_any": sum(i > 0 for i in x)} for v, x in outside.items()}}
json.dump(rep, open(OUT / "results/lab3_qa.json", "w"), indent=2)
print(json.dumps(rep, indent=1))
pick = [s for s in scenes if all((cv2.imread(str(root / f"test_cf/masks/{s}_full.png"), cv2.IMREAD_UNCHANGED) == c).sum() > 400 for c in (4, 5, 6))][:3]
cols = ["full", "no_A", "no_B", "no_C", "no_cart", "no_person", "no_forklift"]
fig, axs = plt.subplots(len(pick), 7, figsize=(20, 2.4 * len(pick)))
for r, s in enumerate(pick):
    for c, v in enumerate(cols):
        axs[r, c].imshow(rd(root / f"test_cf/rgb/{s}_{v}.png").astype(np.uint8)); axs[r, c].set_xticks([]); axs[r, c].set_yticks([]); axs[r, c].grid(False)
        if r == 0:
            axs[r, c].set_title({"no_A": "floor marking removed", "no_B": "wall panel removed", "no_C": "bollard removed"}.get(v, v.replace("_", " ")), fontsize=9)
fig.suptitle("Lab v3: one pose, seven exact renders (A marking under the cart, B panel behind the worker, C bollard beside the forklift)",
             x=0.01, ha="left", fontsize=11, fontweight="semibold")
fig.tight_layout()
save_figure(fig, OUT / "visual_evidence/lab3_counterfactuals.png", "scripts/phase6_lab_qa.py", [OUT / "results/lab3_qa.json"],
            "Three lab v3 test scenes, each rendered seven ways at one pose", dpi=95)
fr = {k: sorted((root / f"{k}/rgb").glob("*.png"))[10:13] for k in ("decor_train", "corrABC_train")}
fig, axs = plt.subplots(2, 6, figsize=(18, 5))
for j, (k, ps_) in enumerate(fr.items()):
    for i, p in enumerate(ps_):
        c = 3 * j + i
        axs[0, c].imshow(rd(p).astype(np.uint8)); axs[0, c].set_title(("decorrelated" if j == 0 else "correlated (all three planted)") + f" {p.stem}", fontsize=8)
        axs[1, c].imshow(cv2.imread(str(root / k / "masks" / p.name), cv2.IMREAD_UNCHANGED), cmap=CM, vmin=0, vmax=6, interpolation="nearest")
for a in axs.ravel():
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
fig.suptitle("Lab v3 training scenes with class masks (cues are labelled floor or structure, never as the object)", x=0.01, ha="left", fontsize=11, fontweight="semibold")
fig.tight_layout()
save_figure(fig, OUT / "visual_evidence/lab3_training_scenes.png", "scripts/phase6_lab_qa.py", [OUT / "results/lab3_qa.json"],
            "Decorrelated and correlated lab v3 training scenes with masks", dpi=95)
