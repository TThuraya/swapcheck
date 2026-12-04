"""Visual QA of the phase 3 corruptions: 4 shift600 images x clean + 6 corruptions (severity 3)."""
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
from swapcheck import plotstyle as ps
from swapcheck.provenance import save_figure
from swapcheck.data import load_ade
from swapcheck.splits import shift_subset
from swapcheck.corruptions import CORRUPTIONS

ps.apply()
ids = shift_subset()[::150][:4]
fig, axs = plt.subplots(len(ids), 7, figsize=(16, 2.4 * len(ids)))
paths = []
for r, iid in enumerate(ids):
    img, _ = load_ade(iid)
    for c, cond in enumerate(["clean"] + CORRUPTIONS):
        if cond == "clean":
            im = img
        else:
            p = Path("data/cache/shift600") / cond / f"{iid}.png"
            paths.append(p)
            im = cv2.imread(str(p))[..., ::-1]
        axs[r, c].imshow(im); axs[r, c].set_xticks([]); axs[r, c].set_yticks([]); axs[r, c].grid(False)
        if r == 0:
            axs[r, c].set_title(cond.replace("_", " "), fontsize=10)
    axs[r, 0].set_ylabel(iid[-8:], fontsize=8)
fig.suptitle("Phase 3 shift conditions (severity 3): weather = fog, frost, snow; secondary = brightness, contrast, noise",
             x=0.01, ha="left", fontsize=11, fontweight="semibold")
fig.tight_layout()
save_figure(fig, "phase_3_field_prediction/visual_evidence/corruption_contact_sheet.png", "scripts/phase3_corruption_sheet.py",
            paths, "Four shift600 images under every phase 3 condition", dpi=100)
