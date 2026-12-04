"""Phase 2 figures and preregistered descriptive analyses.

fig2_1  divergence ratio (vs sham) per candidate, sorted, coloured by recipe kind, accuracy-equivalent marked
fig2_2  accuracy gap vs divergence ratio (does accuracy rank reliance change?)
fig2_3  clean disagreement vs divergence ratio
fig2_4  per-class divergence for the accuracy-equivalent candidates (exploratory)
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from swapcheck import plotstyle as ps
from swapcheck.provenance import save_figure
from swapcheck.reliance import compare
from swapcheck.candidates import BY_NAME, REFERENCES

ps.apply()
P = Path("phase_2_field_pilot")
RES = P / "results"
KCOL = {"architecture": ps.BLUE, "precision": ps.NEUTRAL, "quantisation": ps.AQUA, "pruning": ps.ORANGE, "resolution": ps.VIOLET}
v = pd.read_csv(RES / "h1_verdicts.csv")
v["ratio"] = v[["D_obj_ratio_to_sham", "D_ctx_ratio_to_sham"]].mean(1)
dis_path = RES / "clean_disagreement_reliance300.csv"
if dis_path.exists():
    v = v.merge(pd.read_csv(dis_path), on=["family", "candidate"], how="left")
inputs = [RES / "h1_verdicts.csv", RES / "h1_shifts.csv"]
desc = {}

# fig2_1
fig, axs = plt.subplots(1, 2, figsize=(10.5, 5.2), gridspec_kw={"width_ratios": [1.6, 1]})
for ax, fam in zip(axs, ["b5", "b2"]):
    d = v[v.family == fam].sort_values("ratio")
    y = np.arange(len(d))
    ax.axvspan(0.01, 2, color=ps.GRID, alpha=0.7, lw=0)
    for yi, (_, r) in zip(y, d.iterrows()):
        ax.plot([0.01, r.ratio], [yi, yi], color=KCOL[r.kind], lw=2, solid_capstyle="round", alpha=0.35)
        ax.plot(r.ratio, yi, "o", ms=8 if r.acc_equivalent else 6, color=KCOL[r.kind],
                mfc=KCOL[r.kind] if r.acc_equivalent else ps.SURFACE, mew=1.8)
    ax.set_yticks(y, [f"{c}  ({g:+.1f})" for c, g in zip(d.candidate, d.miou_gap)])
    ax.set_xscale("log"); ax.set_xlim(0.02, max(60, d.ratio.max() * 1.5))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Reliance divergence, x sham noise (log)")
    ax.set_title(f"{fam.upper()} family vs {REFERENCES[fam]}")
    if fam == "b5":
        ax.text(1.9, -0.45, "noise band (<2x sham)", ha="right", va="bottom", fontsize=7.5, color=ps.INK2)
for k, c in KCOL.items():
    axs[1].plot([], [], "o", color=c, label=k)
axs[1].plot([], [], "o", color=ps.INK2, label="filled = within 1 mIoU", ms=8)
axs[1].plot([], [], "o", color=ps.INK2, mfc=ps.SURFACE, label="hollow = loses >1 mIoU")
fig.legend(*axs[1].get_legend_handles_labels(), loc="lower center", ncol=7, fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
fig.suptitle("Reliance divergence per candidate (label: mIoU gap to reference on 1,800 images)", x=0.01, ha="left",
             fontsize=11, fontweight="semibold")
fig.tight_layout()
save_figure(fig, P / "figures/fig2_1_divergence_per_candidate.png", "scripts/phase2_figures.py", inputs,
            "Mean |Delta D| relative to the sham, per candidate; filled = accuracy-equivalent")

# fig2_2 and fig2_3
def scatter(xcol, xlabel, fname, title, key):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for _, r in v.iterrows():
        ax.plot(r[xcol], r.ratio, "o", ms=7, color=KCOL[r.kind], mfc=KCOL[r.kind] if r.acc_equivalent else ps.SURFACE, mew=1.6)
        ax.annotate(r.candidate, (r[xcol], r.ratio), xytext=(4, 2), textcoords="offset points", fontsize=7, color=ps.INK2)
    rho, p = spearmanr(v[xcol], v.ratio)
    desc[key] = {"spearman_rho": float(rho), "p": float(p), "n": int(len(v))}
    ax.set_yscale("log"); ax.set_xlabel(xlabel); ax.set_ylabel("Reliance divergence, x sham (log)")
    ax.set_title(f"{title}\nSpearman rho = {rho:.3f}, n = {len(v)} candidates")
    save_figure(fig, P / f"figures/{fname}", "scripts/phase2_figures.py", inputs, title)

v["abs_gap"] = v.miou_gap.abs()
scatter("abs_gap", "|mIoU gap to reference| (points)", "fig2_2_accuracy_gap_vs_divergence.png",
        "Accuracy gap vs reliance divergence", "accuracy_gap_vs_divergence")
if "clean_disagreement" in v:
    scatter("clean_disagreement", "Clean pixel disagreement with reference", "fig2_3_disagreement_vs_divergence.png",
            "Clean disagreement vs reliance divergence", "disagreement_vs_divergence")

# fig2_4 per-class (exploratory)
rel = RES / "reliance_reliance300"
names = pd.read_csv("data/raw/ADEChallengeData2016/objectInfo150.txt", sep="\t")["Name"].str.split(";").str[0].tolist()
eq = v[v.acc_equivalent == True].candidate.tolist()
per = []
for c in eq:
    fam = BY_NAME[c]["family"]
    m = compare(pd.read_csv(rel / f"{REFERENCES[fam]}.csv.gz"), pd.read_csv(rel / f"{c}.csv.gz"))
    m["absd"] = m[[col for col in m if col.startswith("delta_D_obj") or col.startswith("delta_D_ctx")]].abs().mean(1)
    g = m.groupby("cls").agg(n=("absd", "size"), mean_abs=("absd", "mean")).reset_index()
    g["candidate"] = c
    per.append(g)
if per:
    per = pd.concat(per)
    per = per[per.n >= 15]
    per["class"] = [names[i].split(",")[0] for i in per.cls]
    per.to_csv(RES / "per_class_divergence_exploratory.csv", index=False)
    piv = per.pivot(index="class", columns="candidate", values="mean_abs")
    piv = piv.loc[piv.mean(1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(1.2 + 0.9 * piv.shape[1], 0.32 * len(piv) + 1.6))
    im = ax.imshow(piv.values, cmap="Blues", aspect="auto", vmin=0)
    ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(piv)), piv.index, fontsize=8)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="mean |Delta D| per region", shrink=0.6)
    ax.set_title("Exploratory: where accuracy-equivalent candidates diverge, by class (>=15 regions)")
    save_figure(fig, P / "figures/fig2_4_per_class_divergence.png", "scripts/phase2_figures.py", inputs,
                "Per-class mean |Delta D| for accuracy-equivalent candidates (exploratory)")
# fig2_5 direction: signed object-reliance shift (negative = the candidate keeps predicting the class
# after the object is removed, i.e. leans more on context)
sh = pd.read_csv(RES / "h1_shifts.csv")
sh = sh[(sh.measure == "D_obj") & ~sh.candidate.str.contains("sham")]
g = sh.groupby(["family", "candidate"]).agg(m=("mean_shift", "mean"), lo=("ci_lo", "min"), hi=("ci_hi", "max")).reset_index()
g = g.merge(v[["family", "candidate", "kind", "acc_equivalent", "D_obj_direction"]], on=["family", "candidate"])
g["label"] = g.family.str.upper() + " / " + g.candidate
g = g.sort_values("m")
fig, ax = plt.subplots(figsize=(7.4, 6.2))
for yi, (_, r) in enumerate(g.iterrows()):
    col = KCOL[r.kind]
    ax.plot([r.lo, r.hi], [yi, yi], color=col, lw=2, solid_capstyle="round", alpha=0.55)
    ax.plot(r.m, yi, "o", ms=7, color=col, mfc=col if r.acc_equivalent else ps.SURFACE, mew=1.6)
    if r.D_obj_direction.startswith("SHIFT"):
        ax.annotate("both fills agree", (r.hi, yi), xytext=(6, -3), textcoords="offset points", fontsize=7, color=ps.INK2)
ax.axvline(0, color=ps.INK2, lw=0.8)
ax.axvspan(-0.02, 0.02, color=ps.GRID, alpha=0.7, lw=0)
ax.set_yticks(range(len(g)), g.label, fontsize=8); ax.grid(axis="y", visible=False)
ax.set_xlabel("Change in object reliance vs reference (mean over regions, range of both fills' 95% CIs)")
ax.set_title("Cheaper models lean on context: removing the object hurts them less")
ax.text(-0.019, -0.9, "within +-0.02", fontsize=7.5, color=ps.INK2)
save_figure(fig, P / "figures/fig2_5_direction_object_reliance.png", "scripts/phase2_figures.py", inputs,
            "Signed shift in D_obj per candidate; negative = less reliance on the object's own pixels")
desc["share_with_negative_obj_shift"] = float((g.m < 0).mean())
json.dump(desc, open(RES / "descriptive_analyses.json", "w"), indent=2)
print(json.dumps(desc, indent=1))
print(v[["family", "candidate", "kind", "miou_gap", "acc_equivalent", "D_obj", "D_ctx", "ratio"]].round(2).to_string(index=False))
