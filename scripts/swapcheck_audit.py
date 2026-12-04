"""SwapCheck v1 command line.

  python scripts/swapcheck_audit.py --config configs/lab_audit.json --out phase_5_product_paper/results/audit_lab

Writes decision_record.json (schema-validated), swapcheck_report.pdf (summary + one page per candidate),
candidate_<id>.pdf and summary.png.
"""
import argparse, json, time
from pathlib import Path
from swapcheck.audit import audit
from swapcheck.report import write_reports


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    t = time.time()
    record, items, prepared = audit(cfg, a.out, log=lambda s: print(s, flush=True))
    names = {int(k): v for k, v in cfg.get("class_names", {}).items()}
    h = write_reports(record, prepared, a.out, names)
    print(f"done in {(time.time() - t) / 60:.1f} min · smallest SWAP: {record['recommendation']['smallest_swap']} · record sha256 {h[:16]}")


if __name__ == "__main__":
    main()
