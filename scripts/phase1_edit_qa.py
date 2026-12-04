"""Phase 1: visual and numeric QA of the counterfactual edits, including deliberately broken inputs.

Outputs
  phase_1_frame_audit/visual_evidence/edit_contact_sheet.png
  phase_1_frame_audit/results/edit_qa.json
"""
import json, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from swapcheck.data import ade_val_ids, load_ade
from swapcheck.interventions import select_regions, make_edits, qa_edit, dilate

OUT = Path("phase_1_frame_audit")
CLASSES = [l.split("\t")[-1].split(";")[0].strip() for l in open("data/raw/ADEChallengeData2016/objectInfo150.txt").read().splitlines()[1:]]
rng = np.random.default_rng(1)
ids = ade_val_ids()
pick = rng.choice(len(ids), 60, replace=False)

ok_counts, fails, times, rows = {}, [], [], []
for k in pick:
    img, lab = load_ade(ids[k])
    for cls, R in select_regions(lab, rng):
        t = time.time()
        edits, obj_m, keep, null_m = make_edits(img, R, lab, cls, rng)
        times.append(time.time() - t)
        masks = {"obj": obj_m, "ctx": ~keep, "null": null_m}
        for name, e in edits.items():
            kind = name.split("_")[0]
            ok, why = qa_edit(img, e, R, kind, masks[kind])
            ok_counts.setdefault(name, [0, 0])[0 if ok else 1] += 1
            if not ok:
                fails.append({"image": ids[k], "class": CLASSES[cls], "edit": name, "reason": why})
        if len(rows) < 6 and null_m is not None:
            rows.append((img, R, edits, CLASSES[cls], ids[k]))

# Broken inputs: the QA must reject each of these.
img, lab = rows[0][0], None
R = rows[0][1]
e = rows[0][2]
broken = {
    "no-op object removal": qa_edit(img, img.copy(), R, "obj", dilate(R, 7))[0],
    "mask shifted 40 px (edit leaks outside)": qa_edit(img, e["obj_telea"], R, "obj", np.roll(dilate(R, 7), 40, axis=1))[0],
    "context edit also overwrote the region": qa_edit(img, np.full_like(img, 124), R, "ctx", ~dilate(R, 8))[0],
    "null edit placed on the target": qa_edit(img, e["obj_ringmean"], R, "null", dilate(R, 7))[0],
}
result = {"regions": len(times), "edit_seconds_mean": float(np.mean(times)), "edit_seconds_max": float(np.max(times)),
          "pass_fail_per_edit": ok_counts, "failures": fails,
          "broken_input_tests": {k: ("REJECTED (correct)" if not v else "ACCEPTED (QA defect)") for k, v in broken.items()}}
json.dump(result, open(OUT / "results/edit_qa.json", "w"), indent=2)

cols = ["original", "obj_telea", "obj_ringmean", "ctx_flat", "ctx_shuffle", "null_telea", "null_ringmean"]
fig, ax = plt.subplots(len(rows), len(cols), figsize=(2.6 * len(cols), 2.1 * len(rows)))
for r, (img, R, edits, cname, iid) in enumerate(rows):
    for c, col in enumerate(cols):
        a = ax[r, c]
        a.imshow(img if col == "original" else edits[col])
        if col == "original":
            a.contour(R, levels=[0.5], colors="yellow", linewidths=1.2)
            a.set_ylabel(f"{cname}\n{iid[-8:]}", fontsize=8)
        a.set_xticks([]); a.set_yticks([])
        if r == 0:
            a.set_title(col, fontsize=9)
fig.suptitle("Counterfactual edits per target region (yellow outline = region R)", fontsize=11)
fig.tight_layout()
from swapcheck.provenance import save_figure
save_figure(fig, OUT / "visual_evidence/edit_contact_sheet.png", "scripts/phase1_edit_qa.py",
            [OUT / "results/edit_qa.json"], "Counterfactual edits on 6 ADE20K regions (all fills); QA run on 164 regions", dpi=110)
print(json.dumps({k: v for k, v in result.items() if k != "failures"}, indent=1))
print("first failures:", fails[:5])
