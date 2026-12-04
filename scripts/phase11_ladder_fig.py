"""Phase 11 amendment 3 figure: cue strength ladder. Same scene at each hatch strength; exact reliance per level;
finder cue score vs exact reliance for every candidate (phase 7 magenta decal for comparison)."""
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from swapcheck import plotstyle as ps
from swapcheck.provenance import save_figure

ps.apply()
P = Path("phase_11_review"); R = P / "results"
TH = json.load(open(P / "preregistration/thresholds.json"))["finder"]
LEVELS = [("L0", "data/lab4", R / "studyc", 24, [3]), ("L39", "data/lab4_L39", R / "studyc_L39", 39, [10, 6]),
          ("L54", "data/lab4_L54", R / "studyc_L54", 54, [1, 16])]
COL = {"L0": ps.INK2, "L39": ps.YELLOW, "L54": ps.BLUE, "P7": ps.RED}
SCENE = "000087"   # the study C example scene (fig11_3), same seed at every level

fig = plt.figure(figsize=(10.6, 7.4))
cm = cv2.imread(f"data/lab4/stest_cf/masks/{SCENE}_full.png", cv2.IMREAD_UNCHANGED) == 4
ys, xs = np.where(cm); cy, cx, h = int(ys.max()), int(xs.mean()), 70
for i, (lv, root, _, s, _) in enumerate(LEVELS):
    im = cv2.imread(f"{root}/stest_cf/rgb/{SCENE}_full.png")[..., ::-1]
    ax = fig.add_axes([0.02 + 0.325 * i, 0.745, 0.31, 0.24])
    ax.imshow(im[max(cy - h, 0):cy + h, max(cx - 2 * h, 0):cx + 2 * h]); ax.axis("off")
    ax.set_title(f"({'abc'[i]}) {lv}: hatch change {s} grey levels", fontsize=9, loc="left")

# ---------------------------------------------------------------- exact reliance per level (correlated-trained models)
ax = fig.add_axes([0.07, 0.09, 0.36, 0.61])
ax.axhspan(TH["truth_learned"], 0.26, color=ps.GRID, alpha=0.5, lw=0)
ax.text(18, TH["truth_learned"] + 0.004, "learned (dCR >= 0.05)", fontsize=7.5, color=ps.INK2)
for lv, _, d, s, _ in LEVELS:
    t = pd.read_csv(d / "scored.csv"); corr = t.base.str.contains("scorr")
    q = t.recipe.str.contains("w_bits")
    ax.scatter(np.full(corr.sum(), s) + np.where(q[corr], 1.2, -1.2), t.dCR_exact[corr], s=44, color=COL[lv],
               marker="D", edgecolor=ps.SURFACE, lw=0.8, zorder=3)
    ax.scatter(np.full((~corr).sum(), s), t.dCR_exact[~corr], s=30, facecolor="none", edgecolor=COL[lv], lw=1, zorder=3)
p7 = pd.read_csv("phase_7_shortcut_finder/results/finder_scored.csv"); p7 = p7[p7.factor == "A"]
ax.scatter(np.full(len(p7), 92), p7.dCR_exact, s=30, color=COL["P7"], edgecolor=ps.SURFACE, lw=0.6, zorder=3)
ax.set_xticks([24, 39, 54, 92], ["24\nL0", "39\nL39", "54\nL54", "92\nphase 7\ndecal"])
ax.set_xlim(14, 100); ax.set_ylim(-0.07, 0.26)
ax.set_xlabel("Cue strength (median grey-level change when removed)")
ax.set_ylabel("Exact reliance dCR_A (re-rendered scenes)")
ax.set_title("(d) Models start to rely on the hatch at 39-54", fontsize=9.5, loc="left")
ax.text(16, 0.235, "◆ trained with the cue under the cart\n   (right-shifted ◆ = int4 copy)\n○ benign controls\n● phase 7 zoo, all 12 models",
        fontsize=7.5, color=ps.INK2, va="top")

# ---------------------------------------------------------------- finder cue score vs exact reliance
ax = fig.add_axes([0.56, 0.09, 0.42, 0.61])
ax.axvspan(TH["truth_learned"], 0.27, color=ps.GRID, alpha=0.5, lw=0)
ax.axhline(TH["delta"], color=ps.INK2, ls="--", lw=1)
ax.text(0.265, TH["delta"] + 0.003, f"flag threshold δ = {TH['delta']}", fontsize=7.5, color=ps.INK2, ha="right")
p7id = json.load(open("phase_7_shortcut_finder/results/concept_identity.json"))
cueA = [int(k) for k, v in p7id.items() if v["cue"] == "A"]
y7 = [pd.read_csv(f"phase_7_shortcut_finder/results/discovery/{c}.csv").query("cls == 4 and concept in @cueA").score.max() for c in p7.id]
ax.scatter(p7.dCR_exact, y7, s=40, color=COL["P7"], edgecolor=ps.SURFACE, lw=0.6, zorder=3, label="phase 7 magenta decal (92)")
for lv, _, d, s, _ in LEVELS:
    t = pd.read_csv(d / "scored.csv"); L = t.truth == "LEARNED"
    ax.scatter(t.dCR_exact[~L], t.cue_score[~L], s=30, facecolor="none", edgecolor=COL[lv], lw=1, zorder=3)
    ax.scatter(t.dCR_exact[L], t.cue_score[L], s=60, marker="D", color=COL[lv], edgecolor=ps.INK, lw=0.8, zorder=4,
               label=f"{lv} hatch ({s}); filled = learned")
    off = {"L54_C01": (-62, 10), "L54_C02": (-20, -16), "L39_C03": (8, 6), "L54_C03": (6, -12)}
    for r in t[L].itertuples():
        ax.annotate(f"{r.id} (rank {r.cue_rank})", (r.dCR_exact, r.cue_score), xytext=off.get(r.id, (5, -10)),
                    textcoords="offset points", fontsize=6.8, color=ps.INK2)
ax.set_xlim(-0.07, 0.27); ax.set_ylim(-0.06, 0.11)
ax.set_xlabel("Exact reliance dCR_A (re-rendered scenes)"); ax.set_ylabel("Finder score of the cue concept (cart)")
ax.legend(loc="upper left", fontsize=7.3, frameon=False)
ax.set_title("(e) Learned hatches rank high but stay under δ", fontsize=9.5, loc="left")

save_figure(fig, P / "figures/fig11_4_ladder.png", script="scripts/phase11_ladder_fig.py",
            inputs=[str(d / "scored.csv") for _, _, d, _, _ in LEVELS] + ["phase_7_shortcut_finder/results/finder_scored.csv"],
            description="Amendment 3 cue strength ladder: exact reliance per level and finder cue score vs exact reliance")
