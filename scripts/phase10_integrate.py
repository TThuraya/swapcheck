"""Phase 10, M10d: attach the mechanical results (safe speed from the MATLAB braking model) to the SwapCheck
decision record and re-draw the reports as SwapCheck v2.2.

  PYTHONPATH=. python scripts/phase10_integrate.py

Copies the v2.1 discovery audit (record + evidence) to phase_10_mechanical/results/audit_v2_2_mechanical/,
adds rec["mechanical"] to each candidate that has a braking-model result, and writes the report there.
"""
import json, shutil
from pathlib import Path
import pandas as pd
from swapcheck.report import write_reports

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "phase_9_real_data_v2/results/audit_v2_1_discover"
DST = ROOT / "phase_10_mechanical/results/audit_v2_2_mechanical"
IDMAP = {"S1_plain": "S1", "S5_cf_found": "S5", "Z06": "Z06", "Z07": "Z07", "Z10": "Z10"}


def main():
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC / "evidence", DST / "evidence")
    rec = json.load(open(SRC / "decision_record.json"))
    ss = pd.read_csv(ROOT / "phase_10_mechanical/results/m10a_safe_speed.csv").set_index("model")
    vib = pd.read_csv(ROOT / "phase_10_mechanical/results/m10c_safe_speed_vibration.csv").set_index("model")
    params = json.load(open(ROOT / "phase_10_mechanical/preregistration/params.json"))
    for c in rec["candidates"]:
        m = IDMAP.get(c["id"])
        if m is None or m not in ss.index:
            continue
        r = ss.loc[m]
        c["mechanical"] = {"model_id": m, "latency_ms": float(r.latency_ms), "v_safe_home": float(r.v_safe_home),
                           "v_safe_new": float(r.v_safe_new), "P_target": params["safety"]["P_target"]["base"],
                           "v_safe_new_rough_floor": float(vib.loc[m].new_rough_baseline) if m in vib.index else None,
                           "assumptions": "phase_10_mechanical/preregistration/params.json (baseline values)"}
    r = ss.loc["REF"]
    rec["reference"]["mechanical"] = {"v_safe_home": float(r.v_safe_home), "v_safe_new": float(r.v_safe_new),
                                      "latency_ms": float(r.latency_ms)}
    rec["swapcheck_version"] = "2.2.0"
    json.dump(rec, open(DST / "decision_record.json", "w"), indent=2, default=float)
    h = write_reports(rec, None, DST)
    print("wrote", DST, h[:16])


if __name__ == "__main__":
    main()
