"""Phase 11 study A step 2: ShortcutFinder on the plain B0 of each new seed (phase 7 procedure and thresholds).

  LAB_DATA=lab3 PYTHONPATH=. python3 scripts/phase11_finder_seeds.py 2 3 4 5

Writes phase_11_review/results/discovery_seeds/<id>.csv, flags.json and concept_model_<id>.npz (flagged concepts)
for the repair step. Ground truth is not read here.
"""
import json, sys
from pathlib import Path
from swapcheck.audit import LabModel, load_items
from swapcheck import finder as FD

P = Path("phase_11_review"); out = P / "results/discovery_seeds"; out.mkdir(parents=True, exist_ok=True)
th = json.load(open(P / "preregistration/thresholds.json"))["finder"]
seeds = [int(s) for s in sys.argv[1:]]
items = load_items({"type": "lab", "root": "data/lab3", "split": "corrABC_val"})
pieces, regions = FD.mine(items, skip_target=(1, 2))
km = FD.cluster(pieces, K=th["K"], seed=0)          # before any PyTorch model loads (OpenMP, issue I12)
tests = FD.build_tests(items, pieces, regions)
print(f"{len(items)} images, {len(regions)} regions, {len(pieces)} pieces, {len(tests)} tests", flush=True)
models = {"REF": LabModel({"id": "REF", "base": "zoo3_b2_decor_train_s1"})}
for k in seeds:
    models[f"S1_s{k}"] = LabModel({"id": f"S1_s{k}", "base": f"zoo3_b0_corrABC_train_s{k}"})
rows = FD.run_many(models, items, regions, tests, sham_of="REF")
sham = FD.rank(rows["REF"], rows["REF_SHAM"], th["min_regions"], th["n_boot"]); sham.to_csv(out / "SHAM.csv", index=False)
flags = {"sham": sham[sham.score > th["delta"]][["concept", "cls"]].to_dict("records") if len(sham) else []}
for k in seeds:
    cid = f"S1_s{k}"
    r = FD.rank(rows["REF"], rows[cid], th["min_regions"], th["n_boot"]); r.to_csv(out / f"{cid}.csv", index=False)
    flags[cid] = r[r.score > th["delta"]][["concept", "cls", "score"]].to_dict("records") if len(r) else []
    FD.NumpyConcepts.export(FD.ConceptModel(km, pieces, [f["concept"] for f in flags[cid]]), out / f"concept_model_{cid}.npz")
    print(cid, "flagged", flags[cid], flush=True)
json.dump(flags, open(out / "flags.json", "w"), indent=2, default=float)
FD.concept_summary(pieces, items).to_csv(out / "concepts.csv", index=False)
