"""Phase 11 item 1 figure: the same Webots scene with and without the floor marking, and each model's cart confidence."""
import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from swapcheck import plotstyle as ps
from swapcheck.provenance import save_figure

ps.apply()
P = Path("phase_11_review"); E = json.load(open(P / "results/example_scene.json"))
AUD = Path("phase_11_review/results/audit_repairs/decision_record.json")   # same settings as the v2.1 audit
rec = {c["id"]: c for c in json.load(open(AUD))["candidates"]}
D = Path("data/lab3/test_cf"); s = E["scene"]
ims = [cv2.imread(str(D / "rgb" / f"{s}_{v}.png"))[..., ::-1] for v in ("full", "no_A")]
cart = cv2.imread(str(D / "masks" / f"{s}_full.png"), cv2.IMREAD_UNCHANGED) == 4

fig = plt.figure(figsize=(9.6, 8.2))
for i, (im, t) in enumerate(zip(ims, ["(a) As rendered: floor marking under the cart",
                                      "(b) Same scene and pose, marking removed in Webots"])):
    ax = fig.add_axes([0.015 + 0.49 * i, 0.54, 0.475, 0.42]); ax.imshow(im); ax.contour(cart, [0.5], colors=ps.YELLOW, linewidths=1.4)
    ax.set_title(t, fontsize=9.5, loc="left"); ax.axis("off")
ax = fig.add_axes([0.3, 0.2, 0.47, 0.27])
rows = [("REF", "Reference (SegFormer-B2)"), ("S1", "Small model (B0), plain training"),
        ("S5", "B0, CFD retrained from scratch (phase 8)"), ("P3", "B0, CFD warm repair of the plain B0")]
for y, (k, lab) in enumerate(rows):
    m = E["models"][k]; a, b = 100 * m["p_with"], 100 * m["p_without"]
    col = {"S1": ps.RED, "REF": ps.BLUE, "S5": ps.YELLOW, "P3": ps.GREEN}[k]
    ax.annotate("", (b, y), (a, y), arrowprops=dict(arrowstyle="-|>", color=col, lw=2, mutation_scale=12))
    ax.plot(a, y, "o", color=col, ms=8, mec=ps.SURFACE, mew=1.2)
    ax.text(a, y - 0.2, f"{a:.0f}", ha="center", fontsize=8, color=ps.INK2)
    ax.text(b, y - 0.2, f"{b:.0f}", ha="center", fontsize=8, color=col, weight="semibold")
    extra = "" if k == "REF" else f"\nextra drop vs reference: {100 * m['extra_drop_vs_ref']:.1f} pts"
    ax.text(100.3, y,  f"change {100 * (m['p_without'] - m['p_with']):+.1f} pts{extra}", fontsize=8, color=ps.INK2, va="center")
ax.set_yticks(range(4), [r[1] for r in rows]); ax.set_ylim(3.5, -0.55); ax.grid(axis="y", visible=False)
ax.set_xlim(80, 100); ax.set_xlabel("Mean confidence that the cart's pixels are 'cart' (%):  ● with the marking  →  without it")
ax.set_title("(c) What each model does when only the marking changes", fontsize=9.5, x=-0.6)
ax.spines["right"].set_visible(False)
s1, s5, p3 = rec["S1_s1"], rec["S5_s1"], rec["P3_s1"]
p = [q for q in s1["patterns"] if q.get("flagged")][0]
M = E["models"]
txt = (f"SwapCheck decision (audit of 120 team validation images, without the renders; limits: accuracy -2.0, flag line 3.0):\n"
       f"• plain B0 → DON'T SWAP: accuracy {s1['stage1']['miou_gap']:+.2f} and agreement {100 * (1 - s1['stage1']['disagreement']):.1f} % pass, "
       f"but it loses {100 * p['est']:.1f} points more confidence than the\n   reference when {p['label']} are erased "
       f"(95 % CI lower bound {100 * p['lo']:.1f} > 3.0).\n"
       f"• CFD from scratch → DON'T SWAP: no shortcut flagged, but accuracy {s5['stage1']['miou_gap']:+.2f} mIoU is past the limit.\n"
       f"• CFD warm repair → SWAP: accuracy {p3['stage1']['miou_gap']:+.2f}, agreement {100 * (1 - p3['stage1']['disagreement']):.1f} %, "
       f"0 of 24 patterns flagged.\n"
       f"Over all {E['n_scenes']} rendered scenes the extra drop averages {100 * M['S1']['mean_extra_drop_all_scenes']:+.1f} points (plain), "
       f"{100 * M['S5']['mean_extra_drop_all_scenes']:+.1f} (from scratch) and {100 * M['P3']['mean_extra_drop_all_scenes']:+.1f} (warm repair).")
fig.text(0.015, 0.015, txt, fontsize=8.1, color=ps.INK, wrap=True, va="bottom")
save_figure(fig, P / "figures/fig11_1_worked_example.png", "scripts/phase11_example_fig.py",
            [P / "results/example_scene.json", AUD], "One Webots scene with and without the floor marking; cart confidence per model")
print("ok")
