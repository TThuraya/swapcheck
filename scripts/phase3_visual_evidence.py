"""Phase 3 visual evidence: the same snowy scenes segmented by the reference, by B4 (accuracy-equivalent on clean
images, fails under weather) and by B5 at 384 px (worse on clean images, holds up under weather)."""
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from pathlib import Path
from swapcheck import plotstyle as ps
from swapcheck.provenance import save_figure
from swapcheck.data import load_ade, IGNORE
from swapcheck.models import build_candidate
from swapcheck.candidates import BY_NAME
from swapcheck.splits import shift_subset

ps.apply()
ids = shift_subset()
cache = Path("data/cache/shift600/snow")
names = ["b5_ref", "b4", "b5_r384"]
preds = {}
for n in names:
    seg = build_candidate(BY_NAME[n])
    out = {}
    for i in range(0, len(ids), 8):
        ims = [cv2.imread(str(cache / f"{x}.png"))[..., ::-1].copy() for x in ids[i:i + 8]]
        for x, p in zip(ids[i:i + 8], seg.predict(ims)[0]):
            out[x] = p
    preds[n] = out
    del seg
acc = {n: {} for n in names}
for x in ids:
    lab = load_ade(x)[1]; k = lab != IGNORE
    for n in names:
        acc[n][x] = (preds[n][x][k] == lab[k]).mean() if k.any() else np.nan
# scenes where B4 drops most below the reference while B5-384 stays close
score = {x: (acc["b5_ref"][x] - acc["b4"][x]) - abs(acc["b5_ref"][x] - acc["b5_r384"][x]) for x in ids}
pick = sorted(score, key=score.get, reverse=True)[:3]
rng = np.random.default_rng(0)
cmap = ListedColormap(np.vstack([rng.uniform(0.15, 0.95, (150, 3)), [[1, 1, 1]]]))
fig, axs = plt.subplots(len(pick), 5, figsize=(15, 2.9 * len(pick)))
for r, x in enumerate(pick):
    img, lab = load_ade(x)
    snow = cv2.imread(str(cache / f"{x}.png"))[..., ::-1]
    show = lambda m: np.where(lab == IGNORE, 150, m)
    panels = [(snow, "snow input"), (show(lab), "ground truth")] + [(show(preds[n][x]), f"{n}: pixel acc {acc[n][x]:.2f}") for n in names]
    for c, (im, t) in enumerate(panels):
        a = axs[r, c]
        a.imshow(im) if c == 0 else a.imshow(im, cmap=cmap, vmin=0, vmax=150, interpolation="nearest")
        a.set_title(t, fontsize=9); a.set_xticks([]); a.set_yticks([]); a.grid(False)
    axs[r, 0].set_ylabel(x[-8:], fontsize=8)
fig.suptitle("Under snow: B4 (equal accuracy on clean images) breaks; B5 at 384 px (4.5 points worse on clean images) holds", x=0.01, ha="left",
             fontsize=11, fontweight="semibold")
fig.tight_layout()
save_figure(fig, "phase_3_field_prediction/visual_evidence/snow_ref_vs_b4_vs_r384.png", "scripts/phase3_visual_evidence.py",
            [cache / f"{x}.png" for x in pick], "Three snow scenes: reference, B4 and B5-384 predictions (selected for the contrast)", dpi=105)
print(pick)
