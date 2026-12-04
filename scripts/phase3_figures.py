"""Phase 3 figures: what predicts which candidates lose more than their reference under weather."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from swapcheck import plotstyle as ps
from swapcheck.provenance import save_figure

ps.apply()
P = Path("phase_3_field_prediction"); R = P / "results"
A = pd.read_csv(R / "h3_units_candidate_shift_shift600.csv")
B = pd.read_csv(R / "h3_units_class_shift_shift600.csv")
dec = json.load(open(R / "h3_decision_shift_shift600.json"))
sens = json.load(open(R / "h3_sensitivity_EXPLORATORY.json"))
KCOL = {"architecture": ps.BLUE, "precision": ps.NEUTRAL, "quantisation": ps.AQUA, "pruning": ps.ORANGE, "resolution": ps.VIOLET}
inputs = [R / "h3_units_candidate_shift_shift600.csv", R / "h3_units_class_shift_shift600.csv"]

# fig3_1 disagreement vs excess weather loss
fig, ax = plt.subplots(figsize=(7.6, 4.8))
ax.axhspan(-3, 1.0, color=ps.GRID, alpha=0.5, lw=0)
for _, r in A.iterrows():
    ax.plot(r.disagreement, r.L_weather, "o", ms=8, color=KCOL[r.kind], mec=ps.SURFACE, mew=1.5)
    ax.annotate(r.candidate, (r.disagreement, r.L_weather), xytext=(5, 2), textcoords="offset points", fontsize=7.5, color=ps.INK2)
ax.axhline(1.0, color=ps.INK2, lw=0.8, ls="--")
ax.text(0.198, 1.12, "fails: loses >1 point more than its clean gap", ha="right", fontsize=7.5, color=ps.INK2)
ax.set_ylim(-2, 5.2)
ax.set_xlabel("Clean pixel disagreement with reference (no labels needed)")
ax.set_ylabel("Excess loss under fog, frost, snow (mIoU points)")
ax.set_title("Disagreement on clean images flags most weather failures; low-resolution models are the exception")
for k, c in KCOL.items():
    ax.plot([], [], "o", color=c, label=k)
ax.legend(fontsize=7.5, loc="upper left")
save_figure(fig, P / "figures/fig3_1_disagreement_vs_weather_loss.png", "scripts/phase3_figures.py", inputs,
            "Per candidate: clean disagreement vs excess mIoU loss under weather (shift600)")

# fig3_2 AUROC per predictor (unit A)
names = {"acc_loss": "Clean accuracy gap", "disagreement": "Clean disagreement", "magnitude": "Reliance divergence size",
         "dir_obj": "Reliance direction (object->context)", "dir_ctx": "Context-removal shift"}
A["fail"] = (A.L_weather > 1.0).astype(int)
au = {k: roc_auc_score(A.fail, A[k]) for k in names}
order = sorted(au, key=au.get)
fig, ax = plt.subplots(figsize=(6.8, 3.2))
for i, k in enumerate(order):
    col = ps.BLUE if k in ("magnitude", "dir_obj", "dir_ctx") else ps.NEUTRAL
    ax.barh(i, au[k] - 0.5, left=0.5, height=0.55, color=col)
    ax.text(au[k] + 0.01, i, f"{au[k]:.2f}", va="center", fontsize=8.5)
ax.set_yticks(range(len(order)), [names[k] for k in order]); ax.grid(axis="y", visible=False)
ax.set_xlim(0.5, 1.0); ax.axvline(0.5, color=ps.INK2, lw=0.8)
ax.set_xlabel("AUROC for 'loses >1 point more than reference under weather' (20 candidates, 10 fail)")
ax.set_title("Which clean-data signal flags failing swaps? (blue = from explanations)")
save_figure(fig, P / "figures/fig3_2_auroc_by_predictor.png", "scripts/phase3_figures.py", inputs,
            "Candidate-level AUROC of each clean-data predictor for weather failure (low power: n=20)")

# fig3_3 forest plot: primary + exploratory subsets
rows = [("Preregistered: all 20 candidates, weather", dec["primary"]["B_partial_rho_dir_obj_weather"], True)]
for k, v in sens.items():
    if k.startswith("all (preregistered) | L_weather"):
        continue
    rows.append((k.replace(" | L_weather", ", weather").replace(" | L_all", ", all 6 corruptions"), v, False))
fig, ax = plt.subplots(figsize=(7.8, 4.4))
for i, (lab, v, prim) in enumerate(rows):
    col = ps.INK if prim else ps.BLUE
    ax.plot([v["lo"], v["hi"]], [i, i], color=col, lw=2.2 if prim else 1.6, solid_capstyle="round")
    ax.plot(v["est"], i, "o", ms=8 if prim else 6, color=col, mec=ps.SURFACE, mew=1.4)
ax.axvline(0, color=ps.INK2, lw=0.8)
ax.axvspan(-0.15, 0.15, color=ps.GRID, alpha=0.5, lw=0)
ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("Partial Spearman: object->context shift vs excess loss, given disagreement and accuracy gap (95% CI)")
ax.set_title("Context-leaning models lose less than their disagreement predicts (rows 2-10 exploratory)")
save_figure(fig, P / "figures/fig3_3_direction_effect_forest.png", "scripts/phase3_figures.py", inputs + [R / "h3_sensitivity_EXPLORATORY.json"],
            "Primary H3 statistic and exploratory subsets; shaded = bounded-negative zone (|rho|<0.15)")
print({k: round(v, 3) for k, v in au.items()})
