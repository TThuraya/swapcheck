"""Segmentation accuracy (confusion-matrix mIoU) and cluster bootstrap helpers."""
import numpy as np

from .data import IGNORE, NUM_CLASSES


def confusion(pred, label, n=NUM_CLASSES):
    k = label != IGNORE
    return np.bincount(n * label[k].astype(np.int64) + pred[k], minlength=n * n).reshape(n, n)


def miou(conf):
    inter = np.diag(conf).astype(float)
    union = conf.sum(0) + conf.sum(1) - inter
    valid = conf.sum(1) > 0  # classes present in ground truth
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    return float(np.nanmean(iou[valid]) * 100), iou


def cluster_bootstrap(values, clusters, stat=np.mean, n_boot=2000, seed=0):
    """Percentile CI resampling whole clusters (images), since regions in one image are correlated."""
    rng = np.random.default_rng(seed)
    values, clusters = np.asarray(values, float), np.asarray(clusters)
    uniq, inv = np.unique(clusters, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    est = stat(values)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        boots[b] = stat(values[np.concatenate([groups[i] for i in pick])])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(est), float(lo), float(hi)
