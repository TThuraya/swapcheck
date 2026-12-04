"""Clean pixel disagreement between each candidate and its family reference (preregistered descriptive #2).

  python scripts/clean_disagreement.py --phase phase_2_field_pilot --split reliance300

Writes <phase>/results/clean_disagreement_<split>.csv: share of labelled pixels where the candidate's
argmax differs from the reference's, on clean images only.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from swapcheck.candidates import CANDIDATES, BY_NAME, REFERENCES
from swapcheck.data import load_ade, IGNORE, NUM_CLASSES
from swapcheck.models import build_candidate
from scripts.run_eval import image_ids, jpeg, BATCH


def predictions(spec, ids):
    seg = build_candidate(spec)
    q = spec["recipe"].get("jpeg_q")
    out = []
    for i in range(0, len(ids), BATCH):
        data = [load_ade(x) for x in ids[i:i + BATCH]]
        ims = [d[0] for d in data]
        out += seg.predict(jpeg(ims, q) if q else ims)[0]
    del seg
    torch.mps.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--split", default="reliance300")
    ap.add_argument("--per-class", dest="per_class", action="store_true")
    ap.add_argument("--out-phase", dest="out_phase")
    a = ap.parse_args()
    ids = image_ids(a.split, 0)
    labels = [load_ade(x)[1] for x in ids]
    rows, per = [], []
    for fam, ref in REFERENCES.items():
        ref_pred = predictions(BY_NAME[ref], ids)
        for c in CANDIDATES:
            if c["family"] != fam or c["kind"] == "reference":
                continue
            pred = predictions(c, ids)
            dis = [(p != r)[l != IGNORE].mean() for p, r, l in zip(pred, ref_pred, labels)]
            rows.append({"family": fam, "candidate": c["name"], "clean_disagreement": float(np.mean(dis))})
            if a.per_class:
                diff = np.zeros(NUM_CLASSES); tot = np.zeros(NUM_CLASSES)
                for p, r, l in zip(pred, ref_pred, labels):
                    k = l != IGNORE
                    diff += np.bincount(l[k], weights=(p != r)[k], minlength=NUM_CLASSES)
                    tot += np.bincount(l[k], minlength=NUM_CLASSES)
                per += [{"family": fam, "candidate": c["name"], "cls": k, "pixels": int(tot[k]),
                         "clean_disagreement": float(diff[k] / tot[k])} for k in range(NUM_CLASSES) if tot[k] > 0]
            print(c["name"], round(rows[-1]["clean_disagreement"], 4), flush=True)
    outp = Path(a.out_phase or a.phase) / "results"
    if a.per_class:
        pd.DataFrame(per).to_csv(outp / f"clean_disagreement_per_class_{a.split}.csv", index=False)
    else:
        pd.DataFrame(rows).to_csv(outp / f"clean_disagreement_{a.split}.csv", index=False)


if __name__ == "__main__":
    main()
