"""Firewalled image splits of ADE20K validation.

design   200 images: pilots, timing and threshold calibration. Never used for a gate decision.
confirm  the other 1,800: accuracy for every gate, and the 300-image reliance subset drawn from it.
"""
import numpy as np
from .data import ade_val_ids, list_sha256

SPLIT_SEED = 20261009


def splits():
    ids = ade_val_ids()
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(ids))
    design = sorted(ids[i] for i in perm[:200])
    confirm = sorted(ids[i] for i in perm[200:])
    return {"design": design, "confirm": confirm}


def reliance_subset(n=300):
    conf = splits()["confirm"]
    pick = np.random.default_rng(SPLIT_SEED + 1).choice(len(conf), n, replace=False)
    return sorted(conf[i] for i in pick)


def shift_subset(n=600):
    """Phase 3 outcome images: confirm images NOT in the reliance subset, so predictors and outcomes never share an image."""
    rel = set(reliance_subset())
    pool = [i for i in splits()["confirm"] if i not in rel]
    pick = np.random.default_rng(SPLIT_SEED + 2).choice(len(pool), n, replace=False)
    return sorted(pool[i] for i in pick)


def manifest():
    s = splits()
    r = reliance_subset()
    return {k: {"n": len(v), "sha256": list_sha256(v)} for k, v in {**s, "confirm_reliance300": r, "confirm_shift600": shift_subset()}.items()}
