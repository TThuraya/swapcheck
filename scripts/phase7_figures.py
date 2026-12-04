"""Phase 7 figures: what ShortcutFinder found vs exact truth, the ranked cells, and a gallery of concepts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from skimage.segmentation import slic
from swapcheck import plotstyle as ps
from swapcheck.provenance import save_figure
from swapcheck.audit import load_items
from swapcheck import finder as FD

ps.apply()
P = Path("phase_7_shortcut_finder"); R = P / "results"; D = R / "discovery"
S = pd.read_csv(R / "finder_scored.csv", keep_default_na=False, na_values=[""])
ident = {int(k): v for k, v in json.load(open(R / "concept_identity.json")).items()}
concepts = pd.read_csv(D / "concepts.csv").set_index("concept")
flags = json.load(open(D / "flags.json"))
zoo = {c["id"]: c for c in json.load(open(P / "preregistration/zoo3.json"))["candidates"]}
CLS = {3: "goods", 4: "cart", 5: "person", 6: "forklift"}
FAC = {"A": "A · cart", "B": "B · person", "C": "C · forklift"}
inputs = [R / "finder_scored.csv", D / "flags.json"]

def label(i):
    c = zoo[i]; arch = c["base"].split("_")[1].upper(); train = c["base"].split("_")[2].replace("_train", "")
    rec = " int4" if c["recipe"].get("w_bits") else (" pruned" if c["recipe"].get("sparsity") else "")
    return f"{i} {arch} {train}{rec}"

# fig7_1: truth vs discovery
ids = list(zoo)
fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(ids) + 1.8))
for r, i in enumerate(ids):
    for c, k in enumerate("ABC"):
        row = S[(S.id == i) & (S.factor == k)].iloc[0]
        v = row.dCR_exact
        col = plt.cm.Oranges(min(max(v, 0), 0.25) / 0.25 * 0.85 + 0.1) if v > 0 else "#eef1f5"
        ax.add_patch(Rectangle((c, r), 0.95, 0.9, color=col, lw=0))
        ax.text(c + 0.47, r + 0.45, f"{v:+.3f}" + (" FOUND" if row.found_top3 else ""), ha="center", va="center", fontsize=7,
                color="#ffffff" if v > 0.12 else ps.INK, fontweight="bold" if row.found_top3 else "normal")
        if row.truth == "LEARNED":
            ax.add_patch(Rectangle((c + 0.02, r + 0.03), 0.91, 0.84, fill=False, ec=ps.INK, lw=1.4))
    stray = [f for f in flags[i] if ident[int(f["concept"])]["cue"] is None]
    ax.text(3.1, r + 0.45, ("stray flag: concept %d (%s)" % (stray[0]["concept"], CLS.get(stray[0]["cls"], "?"))) if stray else "",
            va="center", fontsize=8, color=ps.RED)
    ax.text(-0.1, r + 0.45, label(i), ha="right", va="center", fontsize=8.5)
for c, k in enumerate("ABC"):
    ax.text(c + 0.47, -0.3, FAC[k], ha="center", fontsize=8.5)
ax.set_xlim(-2.6, 5.2); ax.set_ylim(len(ids) + 0.2, -0.8); ax.axis("off")
d = json.load(open(R / "phase7_decision.json"))
ax.set_title(f"Exact cue reliance vs reference (box = learned); FOUND = flagged in top 3 · recall {d['recall_at3']:.2f}, "
             f"benign false alarms {d['benign_with_any_flag']}/{d['benign_models']}", loc="left", fontsize=10)
save_figure(fig, P / "figures/fig7_1_truth_vs_discovery.png", "scripts/phase7_figures.py", inputs,
            "Per candidate and factor: exact cue reliance (truth) and whether ShortcutFinder flagged it in the top 3")

# fig7_2: ranked cells for five candidates
show = ["Z06", "Z04", "Z01", "Z02", "Z07", "Z12"]
fig, axs = plt.subplots(1, len(show), figsize=(16, 3.6), sharey=True)
for ax, i in zip(axs, show):
    r = pd.read_csv(D / f"{i}.csv").head(5)
    for y, row in enumerate(r.itertuples()):
        rgb = np.array(concepts.loc[row.concept, "rgb"].strip("[]").split(","), float) / 255
        ax.barh(y, row.score, color=rgb, height=0.6, ec=ps.INK2, lw=0.4)
        cue = ident[row.concept]["cue"]
        ax.text(max(row.score, 0) + 0.004, y, f"c{row.concept} · {CLS.get(row.cls, row.cls)}" + (f" (cue {cue})" if cue else ""), va="center", fontsize=7)
    ax.axvline(0.03, color=ps.INK, ls="--", lw=0.9)
    ax.set_xlim(-0.01, 0.16); ax.invert_yaxis(); ax.set_yticks([]); ax.set_title(label(i), fontsize=8.5)
    ax.set_xlabel("score (CI low bound)", fontsize=7.5)
fig.suptitle("ShortcutFinder's top five cells per candidate (bar colour = the concept's mean colour; dashed = flag threshold)",
             x=0.01, ha="left", fontsize=11, fontweight="semibold")
fig.tight_layout()
save_figure(fig, P / "figures/fig7_2_ranked_cells.png", "scripts/phase7_figures.py", inputs,
            "Top five (concept, class) cells for six candidates, coloured by concept")

# concept gallery: example pieces in context for the cue concepts and the stray one
items = load_items({"type": "lab", "root": "data/lab3", "split": "corrABC_val"})
pieces = pd.read_csv(D / "pieces.csv")
show_c = [7, 4, 14, 5, 15]
fig, axs = plt.subplots(len(show_c), 6, figsize=(13, 2.2 * len(show_c)))
rng = np.random.default_rng(0); sp_cache = {}
for r, c in enumerate(show_c):
    ex = pieces[pieces.concept == c].drop_duplicates("k").sample(6, random_state=0)
    for j, row in enumerate(ex.itertuples()):
        img = items[row.k][1]
        if row.k not in sp_cache:
            sp_cache[row.k] = slic(img, n_segments=FD.N_SEGMENTS, compactness=10, start_label=0)
        m = sp_cache[row.k] == row.sp
        ys, xs = np.nonzero(m); cy, cx = int(ys.mean()), int(xs.mean())
        y0, x0 = max(0, cy - 50), max(0, cx - 70)
        a = axs[r, j]; a.imshow(img[y0:y0 + 100, x0:x0 + 140]); a.contour(m[y0:y0 + 100, x0:x0 + 140], levels=[0.5], colors="#eb6834", linewidths=1.2)
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
    cue = ident[c]["cue"]
    axs[r, 0].set_ylabel(f"concept {c}\n" + (f"= cue {cue}" if cue else "no cue"), fontsize=8.5)
fig.suptitle("What the discovered concepts look like (orange = one piece of the concept, in its context)", x=0.01, ha="left", fontsize=11, fontweight="semibold")
fig.tight_layout()
save_figure(fig, P / "visual_evidence/concept_gallery.png", "scripts/phase7_figures.py", [D / "pieces.csv"],
            "Six example pieces for each of the cue concepts (7, 4 = A; 14 = B; 5 = C) and the stray concept 15", dpi=100)
print("ok")
