"""Phase 4 figures: Q1 validity, the verdict matrix against ground truth, and the deployment outcome."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from swapcheck import plotstyle as ps
from swapcheck.provenance import save_figure

ps.apply()
P = Path("phase_4_known_answer_lab"); R = P / "results"
v = pd.read_csv(R / "verdicts_with_truth.csv", keep_default_na=False, na_values=[""])
pooled = pd.read_csv(R / "truth_per_scene.csv")
dec = json.load(open(R / "phase4_decision.json"))
zoo = {c["id"]: c for c in json.load(open(P / "preregistration/zoo.json"))["candidates"]}
TCOL = {"PLANTED": ps.ORANGE, "NULL": ps.BLUE, "AMBIGUOUS": ps.NEUTRAL}
inputs = [R / "verdicts_with_truth.csv", R / "truth_per_scene.csv"]

# fig4_1 Q1: inpainted vs exact candidate-minus-reference reliance, per scene
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4))
pooled = pooled.merge(v[["id", "truth"]], on="id")
for ax, (q, title, key) in zip(axs, [("OR", "Object removal", "object_pooled_r"), ("CR", "Cue removal (cue pixels known)", "cue_pooled_r")]):
    for t, g in pooled.groupby("truth"):
        ax.plot(g[f"d_{q}_exact"], g[f"d_{q}_inp"], "o", ms=2.5, alpha=0.35, color=TCOL[t], mew=0, label=t.lower())
    lim = np.nanpercentile(np.abs(pooled[[f"d_{q}_exact", f"d_{q}_inp"]].values), 99.5)
    ax.plot([-lim, lim], [-lim, lim], color=ps.INK2, lw=0.8, ls="--")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("Exact (simulator re-render): candidate minus reference")
    ax.set_ylabel("Inpainted estimate: candidate minus reference")
    ax.set_title(f"{title}: r = {dec['q1'][key]:.2f}")
axs[0].legend(fontsize=8, markerscale=3, loc="upper left")
fig.suptitle(f"Q1: do image edits measure what the true counterfactual measures? ({dec['q1']['n_scenes']} scenes x 12 candidates)",
             x=0.01, ha="left", fontsize=11, fontweight="semibold")
fig.tight_layout()
save_figure(fig, P / "figures/fig4_1_q1_inpaint_vs_exact.png", "scripts/phase4_figures.py", inputs,
            "Per scene: inpainted vs exact candidate-minus-reference reliance (object and cue)")

# fig4_2 verdict matrix
order = v.sort_values(["truth", "dCR_exact"], ascending=[False, False])
cols = [("verdict_accuracy", "Accuracy\n(mIoU gap)"), ("verdict_disagreement", "Disagreement"),
        ("verdict_generic", "Generic\nSwapCheck"), ("verdict_factor", "Named-factor\nSwapCheck")]
VC = {"SWAP": "#cfe8d6", "DON'T SWAP": "#f6d3c9", "NOT ENOUGH EVIDENCE": "#ece9df"}
fig, ax = plt.subplots(figsize=(9.6, 0.42 * len(order) + 1.9))
for i, (_, r) in enumerate(order.iterrows()):
    for j, (c, _) in enumerate(cols):
        verdict = r[c]
        wrong = (r.truth == "PLANTED" and verdict == "SWAP") or (r.truth == "NULL" and verdict != "SWAP")
        ax.add_patch(Rectangle((j, i), 0.96, 0.9, color=VC[verdict], lw=0))
        if wrong and r.truth != "AMBIGUOUS":
            ax.add_patch(Rectangle((j + 0.02, i + 0.03), 0.92, 0.84, fill=False, ec=ps.RED, lw=1.6))
        ax.text(j + 0.48, i + 0.47, {"SWAP": "SWAP", "DON'T SWAP": "DON'T", "NOT ENOUGH EVIDENCE": "N.E.E."}[verdict],
                ha="center", va="center", fontsize=8, color=ps.INK)
    c = zoo[r.id]
    rec = c["recipe"]
    extra = "int4" if rec.get("w_bits") == 4 else (f"pruned {int(rec['sparsity'] * 100)}%" if rec.get("sparsity") else "")
    lab = f"{r.id}  {c['arch'].upper()} {extra}".strip()
    ax.text(-0.1, i + 0.47, lab, ha="right", va="center", fontsize=8.5)
    ax.text(len(cols) + 0.1, i + 0.47, f"{r.truth.lower()}  ({r.dCR_exact:+.3f})", ha="left", va="center", fontsize=8.5, color=TCOL[r.truth])
for j, (_, name) in enumerate(cols):
    h = dec["h2"][cols[j][0]]
    ax.text(j + 0.48, -0.35, name, ha="center", va="bottom", fontsize=8.5)
    ax.text(j + 0.48, len(order) + 0.15, f"wrong {h['wrong_swap_rate']:.2f}\nkept {h['correct_swap_kept']:.2f}",
            ha="center", va="top", fontsize=7, color=ps.INK2)
ax.text(len(cols) + 0.1, -0.35, "truth (exact cue reliance vs reference)", ha="left", va="bottom", fontsize=8.5)
ax.set_xlim(-2.2, len(cols) + 2.6); ax.set_ylim(len(order) + 1.1, -1.2); ax.axis("off")
ax.set_title("Known-answer test: verdicts on the team's validation data vs simulator truth (red box = wrong)", loc="left")
save_figure(fig, P / "figures/fig4_2_verdict_matrix.png", "scripts/phase4_figures.py", inputs,
            "Every candidate's verdict under four rules, against exact-counterfactual truth")

# fig4_3 deployment outcome: what the team sees vs what happens when the correlation breaks
fig, ax = plt.subplots(figsize=(6.8, 4.6))
for _, r in v.iterrows():
    ax.plot(r.miou_gap, 100 * r.decor_val_cart_iou_gap, "o", ms=8, color=TCOL[r.truth], mec=ps.SURFACE, mew=1.4)
    ax.annotate(r.id, (r.miou_gap, 100 * r.decor_val_cart_iou_gap), xytext=(4, 3), textcoords="offset points", fontsize=7.5, color=ps.INK2)
for t, c in TCOL.items():
    if (v.truth == t).any():
        ax.plot([], [], "o", color=c, label=t.lower())
ax.legend(fontsize=8)
ax.set_xlabel("mIoU gap to reference on the team's validation set (correlated data)")
ax.set_ylabel("Cart IoU gap when the cue no longer predicts the cart (points)")
ax.set_title("At the same validation gap, shortcut models lose more carts when the cue breaks")
save_figure(fig, P / "figures/fig4_3_deployment_outcome.png", "scripts/phase4_figures.py", inputs,
            "Validation accuracy gap vs cart IoU gap on decorrelated data, by truth label")
print("figures written")
