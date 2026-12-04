"""ADE20K SceneParsing (ADEChallengeData2016) loading.

Annotation PNGs store 0 = "other/unlabelled" and 1..150 = classes. Models predict 0..149,
so labels are shifted by -1 and 0 becomes IGNORE.
"""
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ADE_DIR = ROOT / "data" / "raw" / "ADEChallengeData2016"
IGNORE = 255
NUM_CLASSES = 150


def ade_val_ids():
    return sorted(p.stem for p in (ADE_DIR / "images" / "validation").glob("*.jpg"))


def load_ade(image_id):
    img = np.array(Image.open(ADE_DIR / "images" / "validation" / f"{image_id}.jpg").convert("RGB"))
    ann = np.array(Image.open(ADE_DIR / "annotations" / "validation" / f"{image_id}.png"))
    lab = ann.astype(np.int16) - 1
    lab[ann == 0] = IGNORE
    return img, lab.astype(np.uint8)


def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def list_sha256(items):
    """Hash of an ordered list of strings, used to freeze image subsets."""
    return hashlib.sha256("\n".join(items).encode()).hexdigest()
