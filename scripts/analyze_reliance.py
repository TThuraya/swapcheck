"""Compare each candidate's reliance with its family reference and apply the H1 decision rule.

  python scripts/analyze_reliance.py --phase phase_2_field_pilot --acc accuracy_confirm --rel reliance_reliance500

Reads the frozen thresholds from <phase>/preregistration/thresholds.json (or --thresholds).
Writes <phase>/results/h1_shifts.csv, h1_verdicts.csv, h1_controls.json.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

from swapcheck.candidates import CANDIDATES, REFERENCES
from swapcheck.reliance import region_table, compare, shift_summary
from swapcheck.metrics import cluster_bootstrap
from swapcheck.interventions import FILLS


def load_acc(d):
    return {p.stem: json.load(open(p)) for p in Path(d).glob("*.json")}


def controls(ref_df, th):
    """Validity checks on the reference itself: edits must be effective and local."""
    t = region_table(ref_df)
    t = t[t.p_clean >= th["min_p"]]
    out = {}
    for f_obj, f_null in zip(FILLS["obj"], FILLS["null"]):
        d_obj, d_null = t[f"D_obj_{f_obj}"].dropna(), t[f"D_null_{f_null}"].dropna()
        out[f"obj_{f_obj}"] = {"mean_D_obj": float(d_obj.mean()), "mean_D_null": float(d_null.mean()),
                               "effective": bool(d_obj.mean() >= th["min_effect"]),
                               "local": bool(abs(d_null.mean()) <= th["max_null_ratio"] * d_obj.mean())}
    for f in FILLS["ctx"]:
        d = t[f"D_ctx_{f}"].dropna()
        out[f"ctx_{f}"] = {"mean_D_ctx": float(d.mean()), "effective": bool(d.mean() >= th["min_effect"]), "local": True}
    return out


def divergence(shifts, sham_shifts, th):
    """Primary H1 endpoint. Per measure, over both fills:
    DIVERGED     candidate's mean |shift| CI lower bound > k x the sham's mean |shift| CI upper bound, in both fills
    EQUIVALENT   candidate's mean |shift| CI upper bound <= k x the sham's CI upper bound, in both fills
    UNRESOLVED   otherwise."""
    out = {}
    for meas in ["D_obj", "D_ctx"]:
        c = shifts[shifts.measure == meas].set_index("fill")
        s = sham_shifts[sham_shifts.measure == meas].set_index("fill")
        band = th["k_sham"] * s.abs_ci_hi
        if (c.abs_ci_lo > band).all():
            out[meas] = "DIVERGED"
        elif (c.abs_ci_hi <= band).all():
            out[meas] = "EQUIVALENT"
        else:
            out[meas] = "UNRESOLVED"
        out[f"{meas}_ratio_to_sham"] = float((c.mean_abs_shift / s.mean_abs_shift).mean())
    return out


def direction(shifts, th):
    """Secondary endpoint: systematic signed shift. SHIFT+/SHIFT- if both fills' CIs exclude 0 with the
    same sign and |mean| >= delta; NONE if both CIs lie inside +-delta; else UNRESOLVED."""
    out = {}
    for meas in ["D_obj", "D_ctx"]:
        s = shifts[shifts.measure == meas]
        excl = ((s.ci_lo > 0) | (s.ci_hi < 0)) & (s.mean_shift.abs() >= th["delta"])
        if excl.all() and len(set(np.sign(s.mean_shift))) == 1:
            out[f"{meas}_direction"] = "SHIFT+" if s.mean_shift.iloc[0] > 0 else "SHIFT-"
        elif ((s.ci_lo > -th["delta"]) & (s.ci_hi < th["delta"])).all():
            out[f"{meas}_direction"] = "NONE"
        else:
            out[f"{meas}_direction"] = "UNRESOLVED"
    return out


def h1_verdict(v, controls_ok):
    if not controls_ok:
        return "INDETERMINATE (validity controls failed)"
    eq = v[(v.kind != "sham") & (v.acc_equivalent == True)]
    if eq.empty:
        return "INDETERMINATE (no accuracy-equivalent candidate)"
    div = eq[(eq.D_obj == "DIVERGED") | (eq.D_ctx == "DIVERGED")]
    if len(div):
        return "CONFIRMED: " + ", ".join(div.candidate)
    if ((eq.D_obj == "EQUIVALENT") & (eq.D_ctx == "EQUIVALENT")).all():
        return "BOUNDED NEGATIVE"
    return "INDETERMINATE"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--acc", required=True)
    ap.add_argument("--rel", required=True)
    ap.add_argument("--thresholds")
    a = ap.parse_args()
    res = Path(a.phase) / "results"
    th = json.load(open(a.thresholds or Path(a.phase) / "preregistration" / "thresholds.json"))
    acc = load_acc(res / a.acc)
    rel = {p.name[:-7]: pd.read_csv(p) for p in (res / a.rel).glob("*.csv.gz")}

    all_shifts, verdicts, ctrl = [], [], {}
    controls_ok = True
    for fam, ref in REFERENCES.items():
        if ref not in rel or f"{fam}_sham" not in rel:
            continue
        ctrl[fam] = controls(rel[ref], th)
        sham = shift_summary(compare(rel[ref], rel[f"{fam}_sham"], th["min_p"]), th["n_boot"])
        sham["candidate"], sham["family"] = f"{fam}_sham", fam
        all_shifts.append(sham)
        sham_dir = direction(sham, th)
        ctrl[fam]["sham_direction"] = sham_dir
        fam_ok = all(v["effective"] and v["local"] for k, v in ctrl[fam].items() if k != "sham_direction") \
            and all(d != "SHIFT+" and d != "SHIFT-" for d in sham_dir.values())
        ctrl[fam]["valid"] = fam_ok
        controls_ok &= fam_ok
        for c in CANDIDATES:
            if c["family"] != fam or c["kind"] in ("reference", "sham") or c["name"] not in rel:
                continue
            s = shift_summary(compare(rel[ref], rel[c["name"]], th["min_p"]), th["n_boot"])
            s["candidate"], s["family"] = c["name"], fam
            all_shifts.append(s)
            gap = acc[c["name"]]["miou"] - acc[ref]["miou"] if c["name"] in acc and ref in acc else np.nan
            verdicts.append({"family": fam, "candidate": c["name"], "kind": c["kind"], "miou_gap": gap,
                             "acc_equivalent": bool(gap >= -th["acc_margin"]) if not np.isnan(gap) else None,
                             **divergence(s, sham, th), **direction(s, th)})
    shifts = pd.concat(all_shifts)
    shifts.to_csv(res / "h1_shifts.csv", index=False)
    v = pd.DataFrame(verdicts)
    v.to_csv(res / "h1_verdicts.csv", index=False)
    json.dump(ctrl, open(res / "h1_controls.json", "w"), indent=2)
    pd.set_option("display.width", 200)
    print(json.dumps(ctrl, indent=1))
    print(shifts[["candidate", "measure", "fill", "n_regions", "mean_shift", "ci_lo", "ci_hi", "mean_abs_shift"]].round(4).to_string(index=False))
    print(v.round(3).to_string(index=False))
    verdict = h1_verdict(v, controls_ok)
    json.dump({"h1_verdict": verdict, "controls_ok": controls_ok}, open(res / "h1_decision.json", "w"), indent=2)
    print("H1:", verdict)


if __name__ == "__main__":
    main()
