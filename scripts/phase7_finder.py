"""Phase 7 step 1 (BLIND): run ShortcutFinder for every zoo candidate on the team's validation images only.

  LAB_DATA=lab3 python scripts/phase7_finder.py --zoo phase_7_shortcut_finder/preregistration/zoo3.json

Writes results/discovery/<id>.csv (ranked cells), results/discovery/flags.json, the concept model (pickle) and a
concept summary. Ground truth is not read here; commit these outputs before running phase7_score.py.
"""
import argparse, json, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd

from swapcheck.audit import LabModel, load_items, _free
from swapcheck import finder as FD

P = Path("phase_7_shortcut_finder")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zoo", required=True)
    ap.add_argument("--split", default="corrABC_val")
    a = ap.parse_args()
    th = json.load(open(P / "preregistration/thresholds.json"))
    zoo = json.load(open(a.zoo))
    out = P / "results/discovery"; out.mkdir(parents=True, exist_ok=True)
    items = load_items({"type": "lab", "root": "data/lab3", "split": a.split})
    pieces, regions = FD.mine(items, skip_target=(1, 2))
    km = FD.cluster(pieces, K=th["K"], seed=0)
    tests = FD.build_tests(items, pieces, regions)
    print(f"{len(items)} images, {len(regions)} object regions, {len(pieces)} context pieces, {th['K']} concepts, {len(tests)} tests", flush=True)
    FD.concept_summary(pieces, items).to_csv(out / "concepts.csv", index=False)
    models = {"REF": LabModel(zoo["reference"])}
    for c in zoo["candidates"]:
        models[c["id"]] = LabModel(c)
    allrows = FD.run_many(models, items, regions, tests, sham_of="REF")   # edits computed once per image (issue I13)
    ref_rows = allrows["REF"]
    sham = FD.rank(ref_rows, allrows["REF_SHAM"], th["min_regions"], th["n_boot"])
    sham.to_csv(out / "SHAM.csv", index=False)
    sham_flags = sham[sham.score > th["delta"]][["concept", "cls"]].to_dict("records") if len(sham) else []
    flags = {"sham": sham_flags}
    for c in zoo["candidates"]:
        r = FD.rank(ref_rows, allrows[c["id"]], th["min_regions"], th["n_boot"])
        r.to_csv(out / f"{c['id']}.csv", index=False)
        flags[c["id"]] = r[r.score > th["delta"]][["concept", "cls", "score"]].to_dict("records") if len(r) else []
        pickle.dump(FD.ConceptModel(km, pieces, [f["concept"] for f in flags[c["id"]]]), open(out / f"concept_model_{c['id']}.pkl", "wb"))
        top = r.head(3)[["concept", "cls", "score"]].round(3).to_dict("records") if len(r) else []
        print(c["id"], "flagged", len(flags[c["id"]]), "top3", top, flush=True)
    for n, rws in allrows.items():
        rws.to_csv(out / f"rows_{n}.csv.gz", index=False)
    json.dump(flags, open(out / "flags.json", "w"), indent=2, default=float)
    pickle.dump({"km": km, "pieces_feat": [p["feat"] for p in pieces], "pieces_cls": [p["piece_cls"] for p in pieces]},
                open(out / "concept_space.pkl", "wb"))
    # pieces with their concept, for matching concepts to cues at scoring time (no truth read here)
    pd.DataFrame([{"image": p["image"], "k": p["k"], "region": p["region"], "sp": p["sp"], "concept": p["concept"],
                   "piece_cls": p["piece_cls"]} for p in pieces]).to_csv(out / "pieces.csv", index=False)


if __name__ == "__main__":
    main()
