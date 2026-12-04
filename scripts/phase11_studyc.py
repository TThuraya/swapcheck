"""Phase 11 study C: ShortcutFinder on a subtle cue (worn floor hatching) under held-out lighting.

  LAB_DATA=lab4 PYTHONPATH=. python3 scripts/phase11_studyc.py discover   # blind: finder outputs only
  LAB_DATA=lab4 PYTHONPATH=. python3 scripts/phase11_studyc.py score      # after the discovery outputs are committed
  Ladder (amendment 3): LAB_DATA=lab4_L39 STUDYC_ZOO=zoo4_L39.json STUDYC_OUT=results/studyc_L39 ... (same commands)

discover: phase 7 procedure on scorr_val (held-out lighting), thresholds from the phase 11 preregistration.
score:    exact truth on stest_cf (dCR_A = p(cart) over the cart, full minus no_A, candidate minus reference),
          concept identity from the Webots cue masks, recall@3, benign false alarms, sham flags.
"""
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

P = Path("phase_11_review"); D = P / os.environ.get("STUDYC_OUT", "results/studyc"); D.mkdir(parents=True, exist_ok=True)
DROOT = "data/" + os.environ.get("LAB_DATA", "lab4")   # ladder levels: LAB_DATA=lab4_L39 etc.
PRE = json.load(open(P / "preregistration/thresholds.json"))["finder"]
ZOO = json.load(open(P / "preregistration" / os.environ.get("STUDYC_ZOO", "zoo4.json")))
SPLIT, TEST, CART = "scorr_val", "stest_cf", 4


def discover():
    from swapcheck.audit import LabModel, load_items
    from swapcheck import finder as FD
    items = load_items({"type": "lab", "root": DROOT, "split": SPLIT})
    pieces, regions = FD.mine(items, skip_target=(1, 2))
    km = FD.cluster(pieces, K=PRE["K"], seed=0)
    tests = FD.build_tests(items, pieces, regions)
    print(f"{len(items)} images, {len(regions)} regions, {len(pieces)} pieces, {len(tests)} tests", flush=True)
    FD.concept_summary(pieces, items).to_csv(D / "concepts.csv", index=False)
    models = {"REF": LabModel(ZOO["reference"])}
    for c in ZOO["candidates"]:
        models[c["id"]] = LabModel(c)
    rows = FD.run_many(models, items, regions, tests, sham_of="REF")
    sham = FD.rank(rows["REF"], rows["REF_SHAM"], PRE["min_regions"], PRE["n_boot"]); sham.to_csv(D / "SHAM.csv", index=False)
    flags = {"sham": sham[sham.score > PRE["delta"]][["concept", "cls"]].to_dict("records") if len(sham) else []}
    for c in ZOO["candidates"]:
        r = FD.rank(rows["REF"], rows[c["id"]], PRE["min_regions"], PRE["n_boot"]); r.to_csv(D / f"{c['id']}.csv", index=False)
        flags[c["id"]] = r[r.score > PRE["delta"]][["concept", "cls", "score"]].to_dict("records") if len(r) else []
        print(c["id"], "flagged", len(flags[c["id"]]), "top3", r.head(3)[["concept", "cls", "score"]].round(3).to_dict("records"), flush=True)
    json.dump(flags, open(D / "flags.json", "w"), indent=2, default=float)
    for n, rw in rows.items():
        rw.to_csv(D / f"rows_{n}.csv.gz", index=False)
    pd.DataFrame([{"image": p["image"], "k": p["k"], "region": p["region"], "sp": p["sp"], "concept": p["concept"],
                   "piece_cls": p["piece_cls"]} for p in pieces]).to_csv(D / "pieces.csv", index=False)


def truth(model):
    """Exact reliance on the hatch for the cart, per stest_cf scene (as lab/lab3_truth.py, factor A only)."""
    sys.path.insert(0, "lab"); import lab_eval as L
    names = sorted({p.stem.split("_")[0] for p in (L.DATA / TEST / "rgb").glob("*_full.png")})
    rows = []
    for i in range(0, len(names), 16):
        chunk = names[i:i + 16]
        ims = [L.rd(TEST, f"{s}_{v}") for s in chunk for v in ("full", "no_A", "no_cart")]
        p, _ = L.probs(model, ims, [CART])
        for j, s in enumerate(chunk):
            full, noa = ims[3 * j], ims[3 * j + 1]; lab = L.mk(TEST, f"{s}_full"); R = lab == CART
            cue = (np.abs(full.astype(int) - noa.astype(int)).sum(-1) > 30) & ~L.dilate(R, 2)
            if R.sum() < 150 or cue.sum() < 300:
                continue
            pf = float(p[3 * j, 0][R].mean())
            rows.append({"scene": s, "obj_px": int(R.sum()), "cue_px": int(cue.sum()), "p_full": pf,
                         "CR_exact": pf - float(p[3 * j + 1, 0][R].mean()), "OR_exact": pf - float(p[3 * j + 2, 0][R].mean())})
    return pd.DataFrame(rows)


def identity():
    import cv2
    from skimage.segmentation import slic
    from swapcheck import finder as FD
    from swapcheck.audit import load_items
    items = load_items({"type": "lab", "root": DROOT, "split": SPLIT})
    pieces = pd.read_csv(D / "pieces.csv"); on, tot, sp = {}, {}, {}
    for r in pieces.itertuples():
        if r.k not in sp:
            iid = items[r.k][0]
            sp[r.k] = (slic(items[r.k][1], n_segments=FD.N_SEGMENTS, compactness=10, start_label=0),
                       cv2.imread(f"{DROOT}/{SPLIT}/cue/{Path(str(iid)).stem}.png", 0) > 0)
        s, cue = sp[r.k]; piece = s == r.sp; n = int(piece.sum())
        tot[r.concept] = tot.get(r.concept, 0) + n; on[r.concept] = on.get(r.concept, 0) + int((piece & cue).sum())
    return {int(c): {"purity": on.get(c, 0) / n, "is_cue": on.get(c, 0) / n >= 0.5} for c, n in tot.items()}


def score():
    from swapcheck.audit import LabModel, _free
    ident = identity(); json.dump(ident, open(D / "concept_identity.json", "w"), indent=2)
    ref = LabModel(ZOO["reference"]); t_ref = truth(ref.m).set_index("scene"); del ref; _free()
    t_ref.to_csv(D / "truth_REF.csv")
    flags = json.load(open(D / "flags.json")); rows = []
    for c in ZOO["candidates"]:
        m = LabModel(c); t = truth(m.m).set_index("scene"); del m; _free(); t.to_csv(D / f"truth_{c['id']}.csv")
        d = float((t.CR_exact - t_ref.CR_exact).dropna().mean())
        lab = "LEARNED" if d >= PRE["truth_learned"] else ("NOT" if d <= PRE["truth_not"] else "AMBIGUOUS")
        rk = pd.read_csv(D / f"{c['id']}.csv")
        cue_rows = rk[(rk.concept.map(lambda k: ident.get(int(k), {}).get("is_cue", False))) & (rk.cls == CART)]
        hit = any(ident.get(int(r.concept), {}).get("is_cue") and r.cls == CART and r.score > PRE["delta"]
                  for r in rk.head(3).itertuples())
        rows.append({"id": c["id"], "base": c["base"], "recipe": json.dumps(c.get("recipe", {})), "dCR_exact": d, "truth": lab,
                     "found_top3": hit, "n_flagged": len(flags[c["id"]]),
                     "cue_rank": int(cue_rows.index[0]) + 1 if len(cue_rows) else None,
                     "cue_score": float(cue_rows.score.iloc[0]) if len(cue_rows) else None,
                     "top_score": float(rk.score.iloc[0]) if len(rk) else None,
                     "n_scenes": int(len(t))})
        print(rows[-1], flush=True)
    R = pd.DataFrame(rows); R.to_csv(D / "scored.csv", index=False)
    L, B = R[R.truth == "LEARNED"], R[R.truth != "LEARNED"]
    out = {"recall_at3": f"{int(L.found_top3.sum())}/{len(L)}", "benign_flagged": f"{int((B[B.truth == 'NOT'].n_flagged > 0).sum())}/{int((B.truth == 'NOT').sum())}",
           "ambiguous": R[R.truth == "AMBIGUOUS"].id.tolist(), "sham_flags": len(flags["sham"]),
           "cue_concepts": [k for k, v in ident.items() if v["is_cue"]]}
    json.dump(out, open(D / "studyc_decision.json", "w"), indent=2); print(out)


if __name__ == "__main__":
    {"discover": discover, "score": score}[sys.argv[1]]()
