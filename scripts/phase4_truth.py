"""Phase 4, step 2 (run only after verdicts.csv is committed): ground truth from exact simulator counterfactuals,
the deployment outcome when the shortcut breaks, Q1 validity, and H2 error rates for every verdict variant.

  LAB_DATA=lab2 python scripts/phase4_truth.py
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, "lab")
import lab_eval as L
from scipy.stats import spearmanr
from phase4_verdicts import model_spec, ZOO, TH

P = Path("phase_4_known_answer_lab"); R = P / "results"
TEST = "test_cf"


def main():
    scenes = L.cf_scenes(TEST)
    ref = L.load(model_spec(ZOO["reference"]))
    t_ref = L.truth_and_inpaint(ref, TEST, scenes)
    dec_ref, _, _ = L.accuracy(ref, "decor_val")
    del ref
    truth, pooled = [], []
    for c in ZOO["candidates"]:
        m = L.load(model_spec(c))
        t = L.truth_and_inpaint(m, TEST, scenes)
        dec, _, _ = L.accuracy(m, "decor_val")
        d = t.merge(t_ref, on="scene", suffixes=("", "_ref"))
        for q in ("OR", "CR"):
            d[f"d_{q}_exact"] = d[f"{q}_exact"] - d[f"{q}_exact_ref"]
            d[f"d_{q}_inp"] = d[f"{q}_inp_telea"] - d[f"{q}_inp_telea_ref"]
        d["id"] = c["id"]; pooled.append(d)
        dcr = float(d.d_CR_exact.mean())
        label = "PLANTED" if dcr >= TH["truth_planted"] else ("NULL" if dcr <= TH["truth_null"] else "AMBIGUOUS")
        truth.append({"id": c["id"], "dCR_exact": dcr, "dOR_exact": float(d.d_OR_exact.mean()), "dCR_inp": float(d.d_CR_inp.mean()),
                      "dOR_inp": float(d.d_OR_inp.mean()), "truth": label,
                      "decor_val_cart_iou_gap": dec["cart_iou"] - dec_ref["cart_iou"], "decor_val_miou_gap": dec["miou"] - dec_ref["miou"],
                      "H_exact": float(t.H_exact.mean())})
        print(truth[-1], flush=True)
        del m
    T = pd.DataFrame(truth)
    pooled = pd.concat(pooled)
    pooled.to_csv(R / "truth_per_scene.csv", index=False)
    v = pd.read_csv(R / "verdicts.csv").merge(T, on="id")
    v.to_csv(R / "verdicts_with_truth.csv", index=False)
    rates = {}
    for col in ("verdict_accuracy", "verdict_disagreement", "verdict_generic", "verdict_factor"):
        pl, nu = v[v.truth == "PLANTED"], v[v.truth == "NULL"]
        rates[col] = {"wrong_swap_rate": float((pl[col] == "SWAP").mean()) if len(pl) else None,
                      "correct_swap_kept": float((nu[col] == "SWAP").mean()) if len(nu) else None,
                      "n_planted": len(pl), "n_null": len(nu), "n_ambiguous": int((v.truth == "AMBIGUOUS").sum()),
                      "not_enough_evidence": int((v[col] == "NOT ENOUGH EVIDENCE").sum())}
        r = rates[col]
        r["meets_h2"] = bool(r["wrong_swap_rate"] is not None and r["wrong_swap_rate"] <= TH["h2_wrong_swap_max"]
                             and r["correct_swap_kept"] >= TH["h2_correct_swap_min"])
    # threshold-free view: how well each clean-data signal separates PLANTED from NULL candidates
    from sklearn.metrics import roc_auc_score
    sep = v[v.truth.isin(["PLANTED", "NULL"])].copy()
    y = (sep.truth == "PLANTED").astype(int)
    fac_stat = []
    for i in sep.id:
        cf = pd.read_csv(R / f"cells_factor_{i}.csv")
        fac_stat.append(cf.groupby(["factor", "cls"]).lo.min().max() if len(cf) else np.nan)
    sep["factor_stat"] = fac_stat
    auroc = {}
    if 0 < y.sum() < len(y):
        for name, score in {"accuracy_loss": -sep.miou_gap, "disagreement": sep.disagreement, "named_factor_check": sep.factor_stat}.items():
            auroc[name] = float(roc_auc_score(y, score))
    q1 = {"object_pooled_r": float(np.corrcoef(pooled.d_OR_inp, pooled.d_OR_exact)[0, 1]),
          "object_candidate_spearman": float(spearmanr(T.dOR_inp, T.dOR_exact)[0]),
          "cue_pooled_r": float(np.corrcoef(pooled.d_CR_inp, pooled.d_CR_exact)[0, 1]),
          "cue_candidate_spearman": float(spearmanr(T.dCR_inp, T.dCR_exact)[0]),
          "n_scenes": int(pooled.scene.nunique())}
    q1["object_pass"] = q1["object_pooled_r"] >= TH["q1_min_r"]
    out = {"h2": rates, "q1": q1, "auroc_planted_vs_null": auroc, "gate4_pass": bool(rates["verdict_factor"]["meets_h2"] and q1["object_pass"])}
    json.dump(out, open(R / "phase4_decision.json", "w"), indent=2)
    pd.set_option("display.width", 220)
    print(v[["id", "truth", "dCR_exact", "miou_gap", "disagreement", "decor_val_cart_iou_gap", "verdict_accuracy",
             "verdict_disagreement", "verdict_generic", "verdict_factor"]].round(3).to_string(index=False))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
