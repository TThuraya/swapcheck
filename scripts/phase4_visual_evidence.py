"""Phase 4 visual evidence: the most accurate shortcut model (M08) vs the reference on exact counterfactual pairs.
Same pose, cue present vs cue truly removed by the simulator; heat = p(cart)."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, "lab"); sys.path.insert(0, "scripts")
import lab_eval as L
from phase4_verdicts import model_spec, ZOO
from swapcheck import plotstyle as ps
from swapcheck.provenance import save_figure

ps.apply()
R = Path("phase_4_known_answer_lab/results")
tps = pd.read_csv(R / "truth_per_scene.csv", dtype={"scene": str})
cand = "M08"
d = tps[tps.id == cand].sort_values("d_CR_exact", ascending=False).head(3)
spec = {c["id"]: c for c in ZOO["candidates"]}
ref, m = L.load(model_spec(ZOO["reference"])), L.load(model_spec(spec[cand]))
fig, axs = plt.subplots(len(d), 4, figsize=(13, 2.9 * len(d)))
for i, (_, r) in enumerate(d.iterrows()):
    s = str(r.scene).zfill(6)
    full, nocue = L.rd("test_cf", f"{s}_full"), L.rd("test_cf", f"{s}_no_cue")
    cart = L.mk("test_cf", f"{s}_full") == L.CART
    for j, (model, name) in enumerate([(ref, "reference B2"), (m, f"{cand} (B1, planted)")]):
        p, _ = L.probs(model, [full, nocue], [L.CART])
        for k, (im, pp, tag) in enumerate([(full, p[0, 0], "cue present"), (nocue, p[1, 0], "cue removed (exact)")]):
            a = axs[i, 2 * j + k]
            a.imshow(im); a.imshow(pp, cmap="Oranges", vmin=0, vmax=1, alpha=0.55)
            a.contour(cart, levels=[0.5], colors="#2a78d6", linewidths=0.8)
            a.set_title(f"{name}: {tag}", fontsize=8.5)
            a.set_xlabel(f"p(cart) on cart pixels = {pp[cart].mean():.2f}", fontsize=8.5)
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
fig.suptitle(f"{cand} passes accuracy (-0.29 mIoU) and disagreement, but its confidence in the cart depends on the floor cue",
             x=0.01, ha="left", fontsize=11, fontweight="semibold")
fig.tight_layout()
save_figure(fig, "phase_4_known_answer_lab/visual_evidence/m08_cue_dependence.png", "scripts/phase4_visual_evidence.py",
            [R / "truth_per_scene.csv"], "M08 vs reference on exact counterfactual pairs (3 scenes with the largest cue dependence)", dpi=105)
print(d[["scene", "d_CR_exact", "d_CR_inp"]])
