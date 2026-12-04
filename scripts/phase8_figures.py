"""Phase 8 figures: how much of each shortcut each training method leaves, and what it costs."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from swapcheck import plotstyle as ps
from swapcheck.provenance import save_figure

ps.apply()
P = Path("phase_8_cf_distillation"); R = P / "results"
A = pd.read_csv(R / "students_eval.csv", keep_default_na=False, na_values=[""])
LAB = {"S1_plain": "plain training", "S2_kd": "distillation", "S3_cf_generic": "CF distillation, generic edits",
       "S4_cf_named": "CF distillation, named factors", "S5_cf_found": "CF distillation, discovered factors", "U_decor": "balanced data (reference point)"}
A = A[A.id.isin(LAB)].copy(); A["label"] = A.id.map(LAB)
order = list(LAB)
A = A.set_index("id").reindex([o for o in order if o in set(A.id)]).reset_index()
inputs = [R / "students_eval.csv"]
fig, ax = plt.subplots(figsize=(8.4, 3.9))
y = np.arange(len(A))
ax.axvspan(-0.02, 0.02, color=ps.GRID, alpha=0.7, lw=0, zorder=0); ax.axvline(0, color=ps.INK2, lw=0.8, zorder=1)
ax.barh(y - 0.18, A.dCR_A, height=0.34, color=ps.ORANGE, label="A floor marking → cart", zorder=2)
ax.barh(y + 0.18, A.dCR_B, height=0.34, color=ps.AQUA, label="B wall panel → person", zorder=2)
for yi, (a, b) in enumerate(zip(A.dCR_A, A.dCR_B)):
    ax.text(max(a, 0) + 0.004, yi - 0.18, f"{a:+.3f}", va="center", fontsize=7.5)
    ax.text(max(b, 0) + 0.004, yi + 0.18, f"{b:+.3f}", va="center", fontsize=7.5)
ax.set_yticks(y, A.label); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("Exact shortcut reliance vs the teacher (shaded = benign, within 0.02)")
ax.set_title("How much of each shortcut a B0 trained on the team's correlated data keeps", loc="left")
ax.legend(fontsize=8, loc="lower right")
save_figure(fig, P / "figures/fig8_1_shortcut_left.png", "scripts/phase8_figures.py", inputs, "Exact reliance on shortcuts A and B per training method")
fig, ax = plt.subplots(figsize=(6.6, 4.4))
for _, r in A.iterrows():
    ax.plot(r.corr_val_miou, r.dCR_A, "o", ms=9, color=ps.BLUE if r.id.startswith("S") else ps.NEUTRAL, mec=ps.SURFACE, mew=1.5)
    ax.annotate(r.label, (r.corr_val_miou, r.dCR_A), xytext=(5, 3), textcoords="offset points", fontsize=7.5, color=ps.INK2)
ax.axhspan(-0.02, 0.02, color=ps.GRID, alpha=0.7, lw=0)
ax.set_xlabel("mIoU on the team's (correlated) validation data"); ax.set_ylabel("Exact reliance on the floor marking (A)")
ax.set_title("Removing the shortcut costs in-distribution accuracy", loc="left")
save_figure(fig, P / "figures/fig8_2_tradeoff.png", "scripts/phase8_figures.py", inputs, "Correlated-validation mIoU vs remaining reliance on shortcut A")
print("ok")
