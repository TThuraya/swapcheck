"""Phase 11 ladder textures: the same 45-degree hatch as worn_hatch.png, at higher visual strength.

usage: python3 scripts/phase11_make_hatch.py <out.png> <r> <g> <b> <opacity> <wear 0|1>
Pattern: 512 px, 48-px period diagonal stripes (half paint), on noisy concrete grey 122 (seed 0).
With wear 1 the paint is broken up by a smooth noise field (as the original faint hatch).
"""
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

out, r, g, b, op, wear = sys.argv[1], *map(float, sys.argv[2:6]), int(sys.argv[6])
rng = np.random.default_rng(0); N = 512
yy, xx = np.mgrid[0:N, 0:N]
stripe = (((xx + yy) % 48) < 24).astype(float)
stripe = gaussian_filter(stripe, 1.0)
base = 122 + gaussian_filter(rng.normal(0, 14, (N, N)), 1.2)[..., None] * np.ones(3)
w = gaussian_filter(rng.normal(0, 1, (N, N)), 18); w = (w - w.min()) / (w.max() - w.min())
paint = stripe * (np.clip(2 * w - 0.2, 0, 1) if wear else 1.0) * op
img = base * (1 - paint[..., None]) + np.array([r, g, b]) * paint[..., None]
Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(out)
print(out, np.round(img.reshape(-1, 3).mean(0), 1))
