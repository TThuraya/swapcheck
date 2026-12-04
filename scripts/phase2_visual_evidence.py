"""Phase 2 visual evidence: regions where an accuracy-equivalent candidate and the reference react
differently to removing the object. Shows the photo, the edit, and each model's p(class) map on the edit."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from pathlib import Path
from swapcheck import plotstyle as ps
from swapcheck.provenance import save_figure
from swapcheck.reliance import compare
from swapcheck.data import load_ade
from swapcheck.models import build_candidate
from swapcheck.candidates import BY_NAME
from scripts.run_eval import regions_for

ps.apply()
P = Path("phase_2_field_pilot")
R = P / "results/reliance_reliance300"
names = pd.read_csv("data/raw/ADEChallengeData2016/objectInfo150.txt", sep="\t")["Name"].str.split(",").str[0].str.split(";").str[0].tolist()

for cand in ["b5_p20", "b4"]:
    m = compare(pd.read_csv(R / "b5_ref.csv.gz"), pd.read_csv(R / f"{cand}.csv.gz"))
    m["d"] = m["delta_D_obj_telea"]
    top = m.dropna(subset=["d"]).sort_values("d").head(3)  # candidate keeps the class most after removal
    ref, cm = build_candidate(BY_NAME["b5_ref"]), build_candidate(BY_NAME[cand])
    fig, axs = plt.subplots(len(top), 4, figsize=(12, 2.9 * len(top)))
    for i, (_, r) in enumerate(top.iterrows()):
        img, lab = load_ade(r.image)
        j, cls, Rm, edits, valid = next(x for x in regions_for(r.image, img, lab) if x[0] == r.region)
        e = edits["obj_telea"]
        maps, clean = [], []
        for seg in (ref, cm):
            lg = seg.logits([e, img])
            maps.append(torch.softmax(lg[0], 0)[cls].cpu().numpy())
            clean.append(torch.softmax(lg[1], 0)[cls].cpu().numpy()[Rm].mean())
        axs[i, 0].imshow(img); axs[i, 0].contour(Rm, levels=[0.5], colors="yellow", linewidths=1.2)
        axs[i, 0].set_ylabel(f"{names[cls]}\n{r.image[-8:]}", fontsize=8.5)
        axs[i, 1].imshow(e)
        for k, (mp, nm, pc0) in enumerate([(maps[0], "reference B5", clean[0]), (maps[1], cand, clean[1])]):
            pv = mp[Rm].mean()
            a = axs[i, 2 + k]
            a.imshow(e); a.imshow(mp, cmap="Blues", vmin=0, vmax=1, alpha=0.65)
            a.contour(Rm, levels=[0.5], colors="#eb6834", linewidths=1)
            a.set_xlabel(f"p({names[cls]}) {pc0:.2f} -> {pv:.2f} after removal", fontsize=8.5)
        for a in axs[i]:
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
    for a, t in zip(axs[0], ["photo, region outlined", "object removed (inpainted)", "reference: p(class) after removal", f"{cand}: p(class) after removal"]):
        a.set_title(t, fontsize=9.5)
    acc = {"b5_p20": "+0.18", "b4": "-0.49"}[cand]
    fig.suptitle(f"{cand} (mIoU {acc} vs reference): regions where removing the object costs the candidate least, relative to the reference", x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    save_figure(fig, P / f"visual_evidence/object_removed_{cand}.png", "scripts/phase2_visual_evidence.py",
                [R / "b5_ref.csv.gz", R / f"{cand}.csv.gz"],
                f"Three regions with the largest drop in object reliance for {cand}: p(class) maps after the object is inpainted away", dpi=110)
    del ref, cm
    torch.mps.empty_cache()
print("ok")
