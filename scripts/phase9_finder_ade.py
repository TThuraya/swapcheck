"""Phase 9 (exploratory): ShortcutFinder on real compressed SegFormers (ADE20K), no planted truth available.
What context concepts do smaller candidates newly rely on, and do the flagged candidates match the phase 3
weather failures?"""
import json, pickle, sys
from pathlib import Path
import pandas as pd
from swapcheck.audit import SegformerADEModel, load_items, _free
from swapcheck import finder as FD

P = Path("phase_9_real_data_v2"); out = P / "results/finder_ade"; out.mkdir(parents=True, exist_ok=True)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 150
CANDS = ["b4", "b5_p20", "b5_w8", "b5_w4g32", "b5_r512", "b5_p30"]
items = load_items({"type": "ade", "n": N})
pieces, regions = FD.mine(items, max_regions=3)
km = FD.cluster(pieces, K=32, seed=0)
tests = FD.build_tests(items, pieces, regions)
print(f"{len(items)} images, {len(regions)} regions, {len(pieces)} pieces, {len(tests)} tests", flush=True)
FD.concept_summary(pieces, items).to_csv(out / "concepts.csv", index=False)
models = {"b5_ref": SegformerADEModel({"candidate": "b5_ref"})}
for c in CANDS:
    models[c] = SegformerADEModel({"candidate": c})
rows = FD.run_many(models, items, regions, tests, sham_of="b5_ref", log=lambda m: print(m, flush=True))
res = {}
sham = FD.rank(rows["b5_ref"], rows["b5_ref_SHAM"], 15, 1000); sham.to_csv(out / "SHAM.csv", index=False)
res["sham_flags"] = int((sham.score > 0.03).sum()) if len(sham) else 0
for c in CANDS:
    r = FD.rank(rows["b5_ref"], rows[c], 15, 1000); r.to_csv(out / f"{c}.csv", index=False)
    res[c] = r[r.score > 0.03][["concept", "cls", "score"]].round(3).to_dict("records") if len(r) else []
    print(c, "flags", len(res[c]), res[c][:3], flush=True)
pd.DataFrame([{"image": p["image"], "k": p["k"], "sp": p["sp"], "concept": p["concept"], "piece_cls": p["piece_cls"]} for p in pieces]).to_csv(out / "pieces.csv", index=False)
json.dump(res, open(out / "flags.json", "w"), indent=2, default=float)
