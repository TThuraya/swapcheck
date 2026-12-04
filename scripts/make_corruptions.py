"""Write the corrupted shift600 images once (lossless PNG) so every model sees identical inputs.
data/cache/shift600/<corruption>/<image_id>.png"""
from multiprocessing import Pool
from pathlib import Path
import cv2
from swapcheck.data import load_ade
from swapcheck.splits import shift_subset
from swapcheck.corruptions import CORRUPTIONS, corrupt

OUT = Path("data/cache/shift600")


def work(image_id):
    img, _ = load_ade(image_id)
    for c in CORRUPTIONS:
        p = OUT / c / f"{image_id}.png"
        if not p.exists():
            cv2.imwrite(str(p), corrupt(img, c, image_id)[..., ::-1])
    return image_id


if __name__ == "__main__":
    for c in CORRUPTIONS:
        (OUT / c).mkdir(parents=True, exist_ok=True)
    ids = shift_subset()
    with Pool(8) as pool:
        for k, _ in enumerate(pool.imap_unordered(work, ids), 1):
            if k % 100 == 0:
                print(k, flush=True)
    print("done", len(ids))
