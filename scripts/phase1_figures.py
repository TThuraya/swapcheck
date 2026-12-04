"""Phase 1 figures: design-split pilot (sham v1 vs v2, divergence of pilot candidates) and accuracy vs size."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from swapcheck import plotstyle as ps
from swapcheck.reliance import compare, shift_summary
from swapcheck.provenance import save_figure

ps.apply()
P = Path("phase_1_frame_audit")
R = P / "results/reliance_design_n60"
ref = {"b5": pd.read_csv(R / "b5_ref.csv.gz"), "b2": pd.read_csv(R / "b2_ref.csv.gz")}
rows = [("b5", "b5_sham_v1", "Sham v1 (JPEG after edit)"), ("b5", "b5_sham", "Sham v2 (JPEG before edit)"),
        ("b5", "b5_w8", "B5 int8 weights"), ("b2", "b2_p30", "B2 pruned 30%"),
        ("b5", "b5_p30", "B5 pruned 30%"), ("b5", "b4", "B4 (smaller architecture)")]
stats = []
for fam, name, label in rows:
    s = shift_summary(compare(ref[fam], pd.read_csv(R / f"{name}.csv.gz")), 2000)
    for meas in ["D_obj", "D_ctx"]:
        t = s[s.measure == meas]
        stats.append({"label": label, "measure": meas, "mean": t.mean_abs_shift.mean(),
                      "lo": t.abs_ci_lo.min(), "hi": t.abs_ci_hi.max()})
st = pd.DataFrame(stats)
st.to_csv(P / "results/pilot_divergence_summary.csv", index=False)
sham_hi = st[(st.label.str.startswith("Sham v2"))]["hi"].max()

fig, ax = plt.subplots(figsize=(7.2, 3.6))
labels = [r[2] for r in rows]
for i, lab in enumerate(labels):
    for meas, col, off in [("D_obj", ps.BLUE, -0.12), ("D_ctx", ps.ORANGE, 0.12)]:
        r = st[(st.label == lab) & (st.measure == meas)].iloc[0]
        ax.plot([r.lo, r.hi], [i + off] * 2, color=col, lw=2, solid_capstyle="round")
        ax.plot(r["mean"], i + off, "o", ms=6, color=col, mec=ps.SURFACE, mew=1.5,
                label={"D_obj": "Object removed", "D_ctx": "Context removed"}[meas] if i == 0 else None)
ax.axvspan(1e-3, 2 * sham_hi, color=ps.GRID, alpha=0.6, lw=0)
ax.text(2 * sham_hi * 0.9, 1.5, "noise band\n2x sham v2", ha="right", va="center", fontsize=8, color=ps.INK2)
ax.set_xscale("log"); ax.set_xlim(1.5e-3, 0.4)
ax.set_yticks(range(len(labels)), labels); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("Mean |change in reliance| vs reference, per region (95% CI, log scale)")
ax.set_title("Pilot: compression changes what the model relies on; int8 does not")
ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.18), ncol=2, fontsize=8.5)
save_figure(fig, P / "figures/fig1_2_pilot_divergence.png", "scripts/phase1_figures.py",
            sorted(R.glob("*.csv.gz")), "Design split, 60 images: mean |Delta D| per region vs reference for shams and pilot candidates")

acc = {p.stem: json.load(open(p)) for p in (P / "results/accuracy_design").glob("*.json")}
from swapcheck.candidates import CANDIDATES
kcol = {"reference": ps.INK, "architecture": ps.BLUE, "precision": ps.NEUTRAL, "quantisation": ps.AQUA,
        "pruning": ps.ORANGE, "resolution": ps.VIOLET}
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=False)
for ax, fam in zip(axs, ["b5", "b2"]):
    refm = acc[f"{fam}_ref"]["miou"]
    ax.axhspan(refm - 1, refm + 1, color=ps.GRID, alpha=0.6, lw=0)
    for c in CANDIDATES:
        if c["family"] != fam or c["kind"] == "sham" or c["name"] not in acc:
            continue
        a = acc[c["name"]]
        ax.plot(a["nominal_size_mb"], a["miou"], "o", ms=7, color=kcol[c["kind"]], mec=ps.SURFACE, mew=1.5)
        dy = -11 if c["name"].endswith("w8a8") else 3
        ax.annotate(c["name"], (a["nominal_size_mb"], a["miou"]), xytext=(4, dy), textcoords="offset points", fontsize=7.5, color=ps.INK2)
    ax.set_xscale("log"); ax.set_xlabel("Nominal weight storage (MB, log)"); ax.set_ylabel("mIoU, design split (200 images)")
    ax.set_title(f"{fam.upper()} family")
for k, col in kcol.items():
    axs[1].plot([], [], "o", color=col, label=k)
axs[1].legend(fontsize=7.5, loc="lower right")
fig.suptitle("Design split: accuracy vs storage (shaded = within 1 mIoU point of the reference)", x=0.01, ha="left", fontsize=11, fontweight="semibold")
fig.tight_layout()
save_figure(fig, P / "figures/fig1_3_design_accuracy_vs_size.png", "scripts/phase1_figures.py",
            sorted((P / "results/accuracy_design").glob("*.json")), "Design split accuracy vs nominal size for all candidates")
print(st.round(4).to_string(index=False))
