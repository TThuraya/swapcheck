"""Phase 11 study C figure: the faint hatch cue (held-out lighting) and finder score vs exact truth, phase 7 vs phase 11.

Scene rule: among stest_cf scenes, the one whose cue area (|full - no_A| > 12 grey levels) is at the 75th percentile
(a fairly visible example, not the most visible one).
"""
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from swapcheck import plotstyle as ps
from swapcheck.provenance import save_figure

ps.apply()
P = Path("phase_11_review"); D = Path("data/lab4/stest_cf/rgb")
TH = json.load(open(P / "preregistration/thresholds.json"))["finder"]

# ---------------------------------------------------------------- pick the scene
areas = []
for f in sorted(D.glob("*_full.png")):
    s = f.name[:6]
    a = cv2.imread(str(f)).astype(int); b = cv2.imread(str(D / f"{s}_no_A.png")).astype(int)
    m = np.abs(a - b).max(-1) > 12
    if m.sum() > 300: areas.append((m.sum(), s))
areas.sort(); area, scene = areas[int(0.75 * (len(areas) - 1))]
full = cv2.imread(str(D / f"{scene}_full.png"))[..., ::-1]; noA = cv2.imread(str(D / f"{scene}_no_A.png"))[..., ::-1]
diff = np.abs(full.astype(int) - noA.astype(int)).max(-1)
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
cue = cv2.morphologyEx(cv2.morphologyEx((diff > 12).astype(np.uint8), cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k) > 0
cm = cv2.imread(str(Path("data/lab4/stest_cf/masks") / f"{scene}_full.png"), cv2.IMREAD_UNCHANGED) == 4
ys, xs = np.where(cm); cy, cx = int(ys.max()), int(xs.mean()); h = 70   # zoom on the cart's base, where the hatch is
y0, y1 = max(cy - h, 0), min(cy + h, full.shape[0]); x0, x1 = max(cx - 2 * h, 0), min(cx + 2 * h, full.shape[1])
contrast = float(np.median(diff[cue]))

# ---------------------------------------------------------------- finder score of the cue concept vs exact truth
p7id = json.load(open("phase_7_shortcut_finder/results/concept_identity.json"))
cueA7 = [int(k) for k, v in p7id.items() if v["cue"] == "A"]
s7 = pd.read_csv("phase_7_shortcut_finder/results/finder_scored.csv"); s7 = s7[s7.factor == "A"]
y7 = []
for cid in s7.id:
    r = pd.read_csv(f"phase_7_shortcut_finder/results/discovery/{cid}.csv")
    r = r[(r.concept.isin(cueA7)) & (r.cls == 4)]
    y7.append(r.score.max() if len(r) else np.nan)
s7 = s7.assign(cue_score=y7)
s11 = pd.read_csv(P / "results/studyc/scored.csv")

fig = plt.figure(figsize=(10.4, 7.6))
for i, (im, t) in enumerate([(full, "(a) Held-out lighting, with the hatch"),
                             (noA, "(b) Same scene, re-rendered without it")]):
    ax = fig.add_axes([0.01 + 0.33 * i, 0.53, 0.315, 0.40]); ax.imshow(im)
    if i == 0: ax.contour(cue, [0.5], colors=ps.YELLOW, linewidths=1.0)
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=ps.INK2, lw=0.8, ls=":"))
    ax.set_title(t, fontsize=9, loc="left"); ax.axis("off")
for i, im in enumerate([full, noA]):
    ax = fig.add_axes([0.675, 0.735 - 0.205 * i, 0.31, 0.195]); ax.imshow(im[y0:y1, x0:x1]); ax.axis("off")
    ax.set_title(["(c) Zoom at the cart's base: with", "(d) without"][i], fontsize=8.5, loc="left")
fig.text(0.01, 0.485, f"Scene {scene}: hatch covers {100 * area / cue.size:.1f}% of the frame; median colour change where it is removed "
         f"{contrast:.0f} grey levels (outlined in yellow).\nOver all held-out scenes: median 24 grey levels; the phase 7 magenta decal, measured the same way: 92.", fontsize=8.5, color=ps.INK2)

ax = fig.add_axes([0.08, 0.08, 0.55, 0.34])
ax.axvspan(TH["truth_learned"], 0.27, color=ps.GRID, alpha=0.5, lw=0)
ax.text(0.265, -0.06, "model really uses the cue\n(exact renders, dCR >= 0.05)", fontsize=7.5, color=ps.INK2, ha="right", va="bottom")
ax.axhline(TH["delta"], color=ps.INK2, lw=1, ls="--")
ax.text(0.27, TH["delta"] + 0.003, f"flag threshold δ = {TH['delta']} (fixed)", fontsize=7.5, color=ps.INK2, ha="right")
ax.scatter(s7.dCR_exact, s7.cue_score, s=46, color=ps.RED, edgecolor=ps.SURFACE, lw=0.8, zorder=3,
           label="Phase 7: bright magenta decal (12 models)")
corr = s11.base.str.contains("scorr")
ax.scatter(s11.dCR_exact[corr], s11.cue_score[corr], s=46, marker="D", color=ps.BLUE, edgecolor=ps.SURFACE, lw=0.8, zorder=3,
           label="Phase 11: faint hatch, trained with it under the cart (4)")
ax.scatter(s11.dCR_exact[~corr], s11.cue_score[~corr], s=46, marker="D", facecolor="none", edgecolor=ps.BLUE, lw=1.2, zorder=3,
           label="Phase 11: faint hatch, benign (8)")
ax.set_xlim(-0.07, 0.27); ax.set_ylim(-0.065, 0.12)
ax.set_xlabel("Exact shortcut reliance on the cue, dCR_A (re-rendered scenes)")
ax.set_ylabel("Finder score of the cue concept\n(class cart)")
ax.legend(loc="upper left", fontsize=7.5, frameon=False)
ax.set_title("(e) The finder scores the cue only when the model really uses it", fontsize=9.5, loc="left")

dec = json.load(open(P / "results/studyc/studyc_decision.json"))
nben = int(dec["benign_flagged"].split("/")[0])
txt = ("Study C (blind discovery, phase 7 thresholds, truth after):\n"
       f"• models that learned the faint hatch: {dec['recall_at3'].split('/')[1]} of 12\n"
       f"  (largest exact dCR_A {s11.dCR_exact.max():+.3f}; learned needs >= 0.05)\n"
       f"• hatch concept in any top 3: none\n"
       f"• benign models with any flag: {dec['benign_flagged']}, all compressed,\n"
       f"  all on rack/structure concepts, none on the hatch\n"
       f"• sham flags: {dec['sham_flags']}\n\n"
       "Difficult case (frozen rule): C09, int4 copy of a benign B0.\n"
       f"Top score {s11.set_index('id').top_score['C09']:.3f} (rack concept, forklift); exact dCR_A "
       f"{s11.set_index('id').dCR_exact['C09']:+.3f}.\n"
       "Verdict: flagged for review, but not the planted shortcut;\n"
       "compression changed its use of rack context.")
fig.text(0.68, 0.40, txt, fontsize=8, va="top", color=ps.INK2, linespacing=1.45)

out = P / "figures/fig11_3_subtle_cue.png"
save_figure(fig, out, script="scripts/phase11_studyc_fig.py",
            inputs=[str(D / f"{scene}_full.png"), str(D / f"{scene}_no_A.png"), "phase_11_review/results/studyc/scored.csv",
                    "phase_11_review/results/studyc/studyc_decision.json",
                    "phase_7_shortcut_finder/results/finder_scored.csv", "phase_7_shortcut_finder/results/concept_identity.json"],
            description=f"Study C: faint hatch cue in held-out scene {scene} and finder cue score vs exact truth, phase 7 vs phase 11")
print(out, scene, area, contrast)
