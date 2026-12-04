"""Phase 11 studies A and B: matched-seed results on lab3 test_cf (held out) and corrABC_val.

Per seed k and method: dCR_A vs the reference with a 95% scene-bootstrap interval (scenes resampled, paired with the
reference), corrABC_val mIoU drop vs the matched plain model S1_k, and the two preregistered criteria
(dCR_A <= 0.02, drop <= 1.0). Writes results/seeds/seeds_table.csv, seeds_summary.json and figure fig11_2.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from swapcheck import plotstyle as ps
from swapcheck.provenance import save_figure

ps.apply()
P = Path("phase_11_review"); C = P / "results/cache"; O = P / "results/seeds"; O.mkdir(parents=True, exist_ok=True)
TH = json.load(open(P / "preregistration/thresholds.json"))
BEN, LIM = TH["benign_dCR"], TH["max_corr_miou_drop"]
REF = "zoo3_b2_decor_train_s1"
S1 = {1: "zoo3_b0_corrABC_train_s1", **{k: f"zoo3_b0_corrABC_train_s{k}" for k in range(2, 6)}}
METHODS = {"S1": ("Plain small model (no repair)", lambda k: S1[k]),
           "S5": ("Phase 8 CFD, retrained from scratch", lambda k: "cfd_S5_cf_found" if k == 1 else f"cfd_S5_s{k}"),
           "P3": ("CFD warm repair, self-anchored (selected)", lambda k: f"p11_P3_warm_self_s{k}"),
           "AUG": ("Edited-image augmentation only (baseline)", lambda k: f"p11_P4_aug_warm_s{k}")}


def cr(model):
    d = pd.read_csv(C / f"truth_{model}.csv"); d = d[d.factor == "A"]
    return d.set_index("scene").CR_exact


ref = cr(REF); rng = np.random.default_rng(0)
rows = []
for k in range(1, 6):
    base_acc = json.load(open(C / f"acc_{S1[k]}.json"))["corr_val_miou"]
    for m, (_, fn) in METHODS.items():
        name = fn(k); c = cr(name); s = c.index.intersection(ref.index); diff = (c[s] - ref[s]).values
        boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
        acc = json.load(open(C / f"acc_{name}.json"))
        drop = base_acc - acc["corr_val_miou"]
        rows.append(dict(seed=k, method=m, model=name, dCR_A=diff.mean(), lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5),
                         n_scenes=len(diff), corr_val_miou=acc["corr_val_miou"], drop_vs_S1=drop, decor_cart_iou=acc["decor_cart_iou"],
                         shortcut_ok=diff.mean() <= BEN, acc_ok=drop <= LIM, both=(diff.mean() <= BEN) and (drop <= LIM)))
T = pd.DataFrame(rows); T.to_csv(O / "seeds_table.csv", index=False)
S = {}
for m in METHODS:
    t = T[T.method == m]
    S[m] = dict(label=METHODS[m][0], n=len(t), both=int(t.both.sum()), shortcut_ok=int(t.shortcut_ok.sum()), acc_ok=int(t.acc_ok.sum()),
                dCR_mean=t.dCR_A.mean(), dCR_sd=t.dCR_A.std(), drop_mean=t.drop_vs_S1.mean(), drop_sd=t.drop_vs_S1.std(),
                reduction_pct=100 * (1 - t.dCR_A.mean() / T[T.method == "S1"].dCR_A.mean()),
                failing=[f"seed {r.seed}: " + ("shortcut " + f"{r.dCR_A:.3f}" if not r.shortcut_ok else "") +
                         (" accuracy " + f"{r.drop_vs_S1:.2f}" if not r.acc_ok else "") for r in t.itertuples() if not r.both])
json.dump(S, open(O / "seeds_summary.json", "w"), indent=2, default=float)
for m, s in S.items():
    print(f"{m:4s} both {s['both']}/{s['n']}  dCR {s['dCR_mean']:.3f}±{s['dCR_sd']:.3f}  drop {s['drop_mean']:+.2f}±{s['drop_sd']:.2f}  {s['failing']}")

# ---------------------------------------------------------------- figure: both criteria at once
fig, ax = plt.subplots(figsize=(8.6, 5.2))
ax.add_patch(plt.Rectangle((-1.0, -0.01), LIM + 1.0, BEN + 0.01, color=ps.GREEN, alpha=0.10, lw=0))
ax.text(-0.55, BEN - 0.004, "meets both criteria", color=ps.GREEN, fontsize=8.5, va="top")
ax.axhline(BEN, color=ps.INK2, ls="--", lw=1); ax.axvline(LIM, color=ps.INK2, ls="--", lw=1)
ax.text(1.42, BEN + 0.003, f"shortcut limit {BEN}", fontsize=7.5, color=ps.INK2, ha="right")
ax.text(LIM + 0.02, 0.17, f"accuracy-cost\nlimit {LIM} mIoU", fontsize=7.5, color=ps.INK2, va="top")
sty = {"S1": (ps.RED, "o"), "S5": (ps.YELLOW, "s"), "P3": (ps.GREEN, "D"), "AUG": (ps.BLUE, "^")}
for m, (col, mk) in sty.items():
    t = T[T.method == m]
    ax.errorbar(t.drop_vs_S1, t.dCR_A, yerr=[t.dCR_A - t.lo, t.hi - t.dCR_A], fmt=mk, color=col, ms=7, mec=ps.SURFACE, mew=0.8,
                elinewidth=0.9, capsize=0, label=f"{METHODS[m][0]}: {S[m]['both']}/5 seeds pass")
    for r in t.itertuples():
        ax.annotate(str(r.seed), (r.drop_vs_S1, r.dCR_A), xytext=(5, 3), textcoords="offset points", fontsize=6.5, color=ps.INK2)
ax.set_xlim(-0.6, 1.45); ax.set_ylim(-0.005, 0.18)
ax.set_xlabel("Accuracy cost: corrABC_val mIoU drop vs the matched plain model (points)")
ax.set_ylabel("Shortcut reliance dCR_A on held-out renders\n(candidate minus reference; 95% scene bootstrap)")
ax.legend(loc="center right", fontsize=7.8, frameon=False)
ax.set_title("Five matched seeds: shortcut left vs accuracy paid (labels = seed)", fontsize=10, loc="left")
save_figure(fig, P / "figures/fig11_2_seeds.png", script="scripts/phase11_seeds_table.py",
            inputs=[str(O / "seeds_table.csv")], description="Studies A/B: dCR_A vs accuracy cost, 5 matched seeds, 4 methods")
