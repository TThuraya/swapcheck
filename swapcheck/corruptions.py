"""Deterministic image corruptions (Hendrycks & Dietterich protocol, `imagecorruptions` package) for the
phase 3 shift test. Weather = the primary outcome; lighting and sensor noise = secondary."""
import zlib
import numpy as np
from imagecorruptions import corrupt as _corrupt

WEATHER = ["fog", "frost", "snow"]
OTHER = ["brightness", "contrast", "gaussian_noise"]
CORRUPTIONS = WEATHER + OTHER
SEVERITY = 3


def corrupt(img, name, image_id, severity=SEVERITY):
    """Same output for the same (image, corruption) on every call: the global numpy RNG the package uses is seeded."""
    np.random.seed(zlib.crc32(f"{image_id}|{name}|{severity}".encode()))
    out = _corrupt(img, corruption_name=name, severity=severity)
    return np.ascontiguousarray(out[: img.shape[0], : img.shape[1]]).astype(np.uint8)
