"""Phase 3 (H3): do clean-data reliance measures predict which candidates lose more than their reference
under shift, beyond clean disagreement and the clean accuracy gap?

  python scripts/analyze_h3.py --shift shift_shift600

Unit B (primary): candidate x class. Unit A (secondary): candidate.
Writes phase_3_field_prediction/results/h3_units_class_<shift>.csv, h3_units_candidate_<shift>.csv, h3_decision_<shift>.json.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from swapcheck.candidates import CANDIDATES, REFERENCES
from swapcheck.reliance import compare
from swapcheck.corruptions import WEATHER, CORRUPTIONS

P2 = Path("phase_2_field_pilot/results")
P3 = Path("phase_3_field_prediction")
TH = json.load(open(P3 / "preregistration/thresholds.json")) if (P3 / "preregistration/thresholds.json").exists() else None


def partial_spearman(y, x, covs):
    """Correlation of rank residuals of y and x after regressing each on the ranks of covs (with intercept)."""
    ry, rx = rankdata(y), rankdata(x)
    Z = np.column_stack([np.ones(len(y))] + [rankdata(c) for c in covs])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    a, b = res(ry), res(rx)
    return float(np.corrcoef(a, b)[0, 1])


def cluster_boot(df, fn, cluster="candidate", n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby(cluster)}
    keys = list(groups)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), len(keys), replace=True)
        d = pd.concat([groups[keys[i]] for i in pick])
        try:
            vals.append(fn(d))
        except Exception:
            continue
    vals = np.array([v for v in vals if np.isfinite(v)])
    return float(fn(df)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def excess_loss(c_cond, r_cond, conds):
    """Points the candidate loses relative to its reference under the conditions, beyond its clean gap."""
    clean_gap = c_cond["clean"] - r_cond["clean"]
    return -np.mean([(c_cond[k] - r_cond[k]) - clean_gap for k in conds])


def build_units(shift_dir, min_regions):
    shift = {p.stem: json.load(open(p)) for p in shift_dir.glob("*.json")}
    acc = {p.stem: json.load(open(p)) for p in (P2 / "accuracy_confirm").glob("*.json")}
    dis = pd.read_csv(P2 / "clean_disagreement_reliance300.csv")
    dis_k = pd.read_csv(P3 / "results/clean_disagreement_per_class_reliance300.csv")
    sh = pd.read_csv(P2 / "h1_shifts.csv")
    rel = P2 / "reliance_reliance300"
    unitA, unitB = [], []
    for c in CANDIDATES:
        if c["kind"] in ("reference", "sham") or c["name"] not in shift:
            continue
        ref = REFERENCES[c["family"]]
        if ref not in shift:
            continue
        sc, sr = shift[c["name"]]["conditions"], shift[ref]["conditions"]
        s = sh[sh.candidate == c["name"]]
        unitA.append({
            "candidate": c["name"], "family": c["family"], "kind": c["kind"],
            "L_weather": excess_loss({k: v["miou"] for k, v in sc.items()}, {k: v["miou"] for k, v in sr.items()}, WEATHER),
            "L_all": excess_loss({k: v["miou"] for k, v in sc.items()}, {k: v["miou"] for k, v in sr.items()}, CORRUPTIONS),
            "acc_loss": acc[ref]["miou"] - acc[c["name"]]["miou"],
            "disagreement": float(dis[dis.candidate == c["name"]].clean_disagreement.iloc[0]),
            "magnitude": float(s[s.measure.isin(["D_obj", "D_ctx"])].mean_abs_shift.mean()),
            "dir_obj": -float(s[s.measure == "D_obj"].mean_shift.mean()),
            "dir_ctx": float(s[s.measure == "D_ctx"].mean_shift.mean())})
        m = compare(pd.read_csv(rel / f"{ref}.csv.gz"), pd.read_csv(rel / f"{c['name']}.csv.gz"))
        m["d_obj"] = m[["delta_D_obj_telea", "delta_D_obj_ringmean"]].mean(1)
        m["d_ctx"] = m[["delta_D_ctx_flat", "delta_D_ctx_shuffle"]].mean(1)
        m["absd"] = m[[x for x in m if x.startswith("delta_D_obj") or x.startswith("delta_D_ctx")]].abs().mean(1)
        g = m.groupby("cls").agg(n=("d_obj", "count"), d_obj=("d_obj", "mean"), d_ctx=("d_ctx", "mean"), absd=("absd", "mean"))
        for k, r in g[g.n >= min_regions].iterrows():
            ic = {cond: sc[cond]["per_class_iou"][k] for cond in sc}
            ir = {cond: sr[cond]["per_class_iou"][k] for cond in sr}
            if min(ic.values()) < 0 or min(ir.values()) < 0:  # class absent from the shift images
                continue
            dk = dis_k[(dis_k.candidate == c["name"]) & (dis_k.cls == k)]
            unitB.append({
                "candidate": c["name"], "family": c["family"], "cls": int(k), "n_regions": int(r.n),
                "L_weather": 100 * excess_loss(ic, ir, WEATHER), "L_all": 100 * excess_loss(ic, ir, CORRUPTIONS),
                "acc_loss": 100 * (acc[ref]["per_class_iou"][k] - acc[c["name"]]["per_class_iou"][k]),
                "disagreement": float(dk.clean_disagreement.iloc[0]) if len(dk) else np.nan,
                "magnitude": float(r.absd), "dir_obj": -float(r.d_obj), "dir_ctx": float(r.d_ctx)})
    return pd.DataFrame(unitA), pd.DataFrame(unitB).dropna()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shift", required=True)
    ap.add_argument("--min-regions", type=int, default=TH["min_regions"] if TH else 10)
    a = ap.parse_args()
    A, B = build_units(P3 / "results" / a.shift, a.min_regions)
    A.to_csv(P3 / f"results/h3_units_candidate_{a.shift}.csv", index=False)
    B.to_csv(P3 / f"results/h3_units_class_{a.shift}.csv", index=False)
    covs = ["disagreement", "acc_loss"]
    out = {"n_candidates": len(A), "n_class_units": len(B), "primary": {}, "secondary": {}}
    # primary: unit B, weather outcome, partial Spearman of each reliance measure given disagreement and accuracy
    for pred in ["dir_obj", "dir_ctx", "magnitude"]:
        est, lo, hi = cluster_boot(B, lambda d: partial_spearman(d.L_weather.values, d[pred].values, [d[c].values for c in covs]),
                                   n_boot=TH["n_boot"] if TH else 500)
        out["primary" if pred == "dir_obj" else "secondary"][f"B_partial_rho_{pred}_weather"] = {"est": est, "lo": lo, "hi": hi}
    for pred in ["dir_obj", "dir_ctx", "magnitude", "disagreement", "acc_loss"]:
        est, lo, hi = cluster_boot(B, lambda d: float(pd.Series(d[pred].values).corr(pd.Series(d.L_weather.values), method="spearman")),
                                   n_boot=TH["n_boot"] if TH else 500)
        out["secondary"][f"B_spearman_{pred}_weather"] = {"est": est, "lo": lo, "hi": hi}
    # unit A: AUROC for "loses > fail_margin points more than the reference under weather"
    margin = TH["fail_margin"] if TH else 1.0
    A["fail"] = (A.L_weather > margin).astype(int)
    out["secondary"]["A_n_fail"] = int(A.fail.sum())
    if 0 < A.fail.sum() < len(A):
        for pred in ["dir_obj", "dir_ctx", "magnitude", "disagreement", "acc_loss"]:
            out["secondary"][f"A_auroc_{pred}"] = float(roc_auc_score(A.fail, A[pred]))
    for pred in ["dir_obj", "dir_ctx", "magnitude"]:
        out["secondary"][f"A_partial_rho_{pred}_weather"] = partial_spearman(A.L_weather.values, A[pred].values, [A[c].values for c in covs])
    p = out["primary"]["B_partial_rho_dir_obj_weather"]
    bound = TH["equiv_bound"] if TH else 0.15
    if p["lo"] > 0 or p["hi"] < 0:
        verdict = "CONFIRMED" + (" (more object->context shift predicts MORE excess loss)" if p["est"] > 0 else " (more object->context shift predicts LESS excess loss)")
    elif p["lo"] > -bound and p["hi"] < bound:
        verdict = f"BOUNDED NEGATIVE (|partial rho| < {bound})"
    else:
        verdict = "INDETERMINATE"
    out["h3_verdict"] = verdict
    json.dump(out, open(P3 / f"results/h3_decision_{a.shift}.json", "w"), indent=2)
    pd.set_option("display.width", 200)
    print(A.round(3).to_string(index=False))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
