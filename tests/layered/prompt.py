"""Ground prompt from the segmentation alone (no hand-written scene description): ADE classes present on
the ground, most common first.   .venv/bin/python tests/layered/prompt.py"""
import numpy as np
from common import load
NAMES = {9: "grass lawn", 13: "bare earth", 6: "asphalt or concrete pavement", 11: "concrete sidewalk", 3: "floor",
         29: "field", 46: "sand", 52: "dirt path", 91: "dirt track", 94: "land", }
tot = {}
for c in load(level=False):
    u, n = np.unique(c.seg[c.layer == 1], return_counts=True)
    for a, b in zip(u, n): tot[int(a)] = tot.get(int(a), 0) + int(b)
T = sum(tot.values())
parts = [NAMES[k] for k, v in sorted(tot.items(), key=lambda x: -x[1]) if v / T > 0.02 and k in NAMES]
print("top-down aerial photograph of the ground, " + ", ".join(parts) +
      ", natural daylight, high detail, sharp, photorealistic texture")
