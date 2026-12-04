"""Phase 4 lab QA: (1) contact sheet of training scenes and counterfactual quadruples with masks;
(2) exactness: pixels outside the removed object's mask (dilated for shadows) must not change, robot pose identical.
  python scripts/phase4_lab_qa.py data/lab_smoke [--out-name smoke]"""
import json, sys
from pathlib import Path
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from swapcheck import plotstyle as ps
from swapcheck.provenance import save_figure

ps.apply()
root = Path(sys.argv[1]); tag = sys.argv[3] if len(sys.argv) > 3 else root.name
CMAP = ListedColormap(["#000000", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"])
rd = lambda p: cv2.imread(str(p))[..., ::-1]
mk = lambda p: cv2.imread(str(p), cv2.IMREAD_UNCHANGED)

meta = [json.loads(l) for l in open(root / "test_cf/metadata.jsonl")]
scenes = sorted({m["frame"].split("_")[0] for m in meta})
report = {"scenes": len(scenes), "pose_identical": 0, "max_outside_change_no_cart": [], "cart_px_full": [], "cue_visible_px": []}
for s in scenes:
    poses = [tuple(m["robot_pose_read"]) for m in meta if m["frame"].startswith(s)]
    report["pose_identical"] += int(len(set(poses)) == 1)
    full, nocart = rd(root / f"test_cf/rgb/{s}_full.png").astype(int), rd(root / f"test_cf/rgb/{s}_no_cart.png").astype(int)
    m_full = mk(root / f"test_cf/masks/{s}_full.png")
    cart = m_full == 4
    allowed = cv2.dilate(cart.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)  # cart plus its shadow neighbourhood
    diff = np.abs(full - nocart).sum(-1)
    report["max_outside_change_no_cart"].append(int(diff[~allowed].max()))
    report["cart_px_full"].append(int(cart.sum()))
    nocue = rd(root / f"test_cf/rgb/{s}_no_cue.png").astype(int)
    report["cue_visible_px"].append(int((np.abs(full - nocue).sum(-1) > 30).sum()))
json.dump(report, open(f"phase_4_known_answer_lab/results/lab_qa_{tag}.json", "w"), indent=2)
print(json.dumps(report))

cols = 4
rows = [("decor", f) for f in sorted((root / "decor/rgb").glob("*.png"))[:2]] + [("corr", f) for f in sorted((root / "corr/rgb").glob("*.png"))[:2]]
fig, axs = plt.subplots(2 + 2, cols, figsize=(13, 10.5))
for r in range(2):
    s = scenes[r]
    for c, v in enumerate(["full", "no_cart", "no_cue", "none"]):
        axs[2 * r, c].imshow(rd(root / f"test_cf/rgb/{s}_{v}.png")); axs[2 * r, c].set_title(f"scene {s}: {v}", fontsize=9)
        axs[2 * r + 1, c].imshow(mk(root / f"test_cf/masks/{s}_{v}.png"), cmap=CMAP, vmin=0, vmax=6, interpolation="nearest")
for a in axs.ravel():
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
fig.suptitle("Exact counterfactuals: the same pose rendered with the cart, the floor cue, or both removed (row 2/4: class masks)",
             x=0.01, ha="left", fontsize=11, fontweight="semibold")
fig.tight_layout()
save_figure(fig, f"phase_4_known_answer_lab/visual_evidence/counterfactual_quadruples_{tag}.png", "scripts/phase4_lab_qa.py",
            sorted((root / "test_cf/rgb").glob("*.png"))[:8], "Two lab scenes rendered four ways at one pose, with class masks", dpi=100)
fig, axs = plt.subplots(2, 4, figsize=(13, 5))
for i, (mode, f) in enumerate(rows):
    axs[0, i].imshow(rd(f)); axs[0, i].set_title(f"{mode}: {f.stem}", fontsize=9)
    axs[1, i].imshow(mk(root / mode / "masks" / f.name), cmap=CMAP, vmin=0, vmax=6, interpolation="nearest")
for a in axs.ravel():
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
fig.suptitle("Training scenes: decorrelated (cue placed on its own) vs correlated (cue always under the cart)", x=0.01, ha="left", fontsize=11, fontweight="semibold")
fig.tight_layout()
save_figure(fig, f"phase_4_known_answer_lab/visual_evidence/training_scenes_{tag}.png", "scripts/phase4_lab_qa.py",
            [f for _, f in rows], "Decorrelated and correlated lab training scenes with masks", dpi=100)
