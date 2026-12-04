"""Re-draw the SwapCheck report from an existing audit folder, without running any model.

  python scripts/swapcheck_report.py --out phase_9_real_data_v2/results/audit_v2_1_discover

Reads decision_record.json and evidence/*.npz; writes swapcheck_report.pdf, candidate_<id>.pdf/.png and summary.png.
"""
import argparse, json
from swapcheck.report import write_reports


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    record = json.load(open(f"{a.out}/decision_record.json"))
    h = write_reports(record, None, a.out)
    print(f"report written to {a.out} · record sha256 {h[:16]}")


if __name__ == "__main__":
    main()
