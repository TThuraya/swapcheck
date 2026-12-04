"""Phase 7 step 2 (after the discovery outputs are committed): score ShortcutFinder against ground truth.

Truth per (candidate, factor): exact cue reliance vs the reference on test_cf (lab/lab3_truth.py);
LEARNED if dCR >= truth_learned, NOT if dCR <= truth_not, else AMBIGUOUS.
Concept identity: a concept IS cue k if at least `purity_min` of its validation pieces' pixels lie on cue k's
pixels (colour oracle factors.RULES / IMG_RULES on the validation images; evaluation only).
Hit for (candidate, learned factor k): a flagged cell in the candidate's top 3 whose concept is cue k and whose
class is k's object. False alarm: any flagged cell on a candidate with no learned factor, or a flagged cell
whose concept is no cue.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from skimage.segmentation import slic

sys.path.insert(0, "lab")
from swapcheck.audit import LabModel, load_items, _free
from swapcheck import finder as FD
from swapcheck import factors as FAC
import lab3_truth as T

P = Path("phase_7_shortcut_finder"); D = P / "results/discovery"
CUE_RULE = {"A": ("magenta", 1), "B": ("cyan", 2), "C": ("lime", 2)}
OBJ = {"A": 4, "B": 5, "C": 6}


def concept_identity(items):
    pieces = pd.read_csv(D / "pieces.csv")
    cue_masks = {}
    for k, (iid, img, lab) in enumerate(items):
        cue_masks[k] = {c: FAC.factor_mask(img, lab, {"name": c, "rule": r, "on_class": cl, "min_px": 1})
                        for c, (r, cl) in CUE_RULE.items()}
    on, tot = {}, {}
    sp_cache = {}
    for row in pieces.itertuples():
        if row.k not in sp_cache:
            sp_cache[row.k] = slic(items[row.k][1], n_segments=FD.N_SEGMENTS, compactness=10, start_label=0)
        piece = sp_cache[row.k] == row.sp
        n = int(piece.sum()); tot[row.concept] = tot.get(row.concept, 0) + n
        for c, m in cue_masks[row.k].items():
            if m is not None:
                on[(row.concept, c)] = on.get((row.concept, c), 0) + int((piece & m).sum())
    ident = {}
    for concept, n in tot.items():
        best = max("ABC", key=lambda c: on.get((concept, c), 0))
        ident[int(concept)] = {"cue": best if on.get((concept, best), 0) / n >= TH["purity_min"] else None,
                               "purity": {c: on.get((concept, c), 0) / n for c in "ABC"}}
    return ident


TH = json.load(open(P / "preregistration/thresholds.json"))


def main():
    zoo = json.load(open(P / "preregistration/zoo3.json"))
    items = load_items({"type": "lab", "root": "data/lab3", "split": "corrABC_val"})
    ident = concept_identity(items)
    json.dump(ident, open(P / "results/concept_identity.json", "w"), indent=2)
    names = T.scenes("test_cf")
    ref = LabModel(zoo["reference"]); t_ref = T.truth(ref.m, "test_cf", names); del ref; _free()
    flags = json.load(open(D / "flags.json"))
    rows = []
    for c in zoo["candidates"]:
        m = LabModel(c); t = T.truth(m.m, "test_cf", names); del m; _free()
        pm = T.per_model(t, t_ref).set_index("factor")
        rank = pd.read_csv(D / f"{c['id']}.csv")
        top3 = rank.head(3)
        for k in "ABC":
            d = float(pm.loc[k, "dCR"])
            label = "LEARNED" if d >= TH["truth_learned"] else ("NOT" if d <= TH["truth_not"] else "AMBIGUOUS")
            hit_cells = [r for r in top3.itertuples() if r.score > TH["delta"] and ident[int(r.concept)]["cue"] == k and r.cls == OBJ[k]]
            rows.append({"id": c["id"], "factor": k, "dCR_exact": d, "truth": label, "found_top3": bool(hit_cells),
                         "n_flagged": len(flags[c["id"]])})
        print(c["id"], {k: round(float(pm.loc[k, "dCR"]), 3) for k in "ABC"}, "flags", len(flags[c["id"]]), flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(P / "results/finder_scored.csv", index=False)
    learned = R[R.truth == "LEARNED"]
    per_model = R.groupby("id").agg(any_learned=("truth", lambda s: (s == "LEARNED").any()), n_flagged=("n_flagged", "first"))
    benign = per_model[~per_model.any_learned]
    stray = 0
    for i in R.id.unique():
        for f in flags[i]:
            cue = ident[int(f["concept"])]["cue"]
            truth_k = R[(R.id == i) & (R.factor == cue)].truth.iloc[0] if cue else None
            stray += int(cue is None or truth_k != "LEARNED")
    out = {"recall_at3": float(learned.found_top3.mean()) if len(learned) else None, "n_learned_pairs": int(len(learned)),
           "benign_models": int(len(benign)), "benign_with_any_flag": int((benign.n_flagged > 0).sum()),
           "false_alarm_rate_benign": float((benign.n_flagged > 0).mean()) if len(benign) else None,
           "stray_flags_total": int(stray), "sham_flags": len(flags["sham"]),
           "concepts_identified": {k: [c for c, v in ident.items() if v["cue"] == k] for k in "ABC"}}
    out["gate7_pass"] = bool(out["recall_at3"] is not None and out["recall_at3"] >= TH["recall_min"]
                             and out["false_alarm_rate_benign"] is not None and out["false_alarm_rate_benign"] <= TH["false_alarm_max"]
                             and out["sham_flags"] == 0)
    json.dump(out, open(P / "results/phase7_decision.json", "w"), indent=2)
    print(R.round(3).to_string(index=False)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
