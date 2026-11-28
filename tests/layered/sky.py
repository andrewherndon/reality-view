"""Pipeline L, environment layer: an equirect panorama at infinity from sky pixels and far scenery
(depth > FAR), seen from the car. Everything no camera saw is filled by pull-push (smooth colour
diffusion) — no generator: sky is the one place where a smooth guess is as good as the truth, and
far tree lines at infinity don't parallax anyway.

    .venv/bin/python tests/layered/sky.py   → tests/t4/viewer/layered/env.jpg (2048x1024)
"""
import json
import cv2
import numpy as np
from PIL import Image

from common import OUT, VIEWER, load, rays

FAR = 30.0
W, H = 2048, 1024
cams = load()
gains = json.load(open(OUT / "ground/meta.json"))["gains"]
acc = np.zeros((H, W, 3)); wsum = np.zeros((H, W))
for c in cams:
    h, w = c.img.shape[:2]
    wd, _ = rays(c, h, w)
    d = wd / np.linalg.norm(wd, axis=-1, keepdims=True)
    dep = cv2.resize(c.depth, (w, h), interpolation=cv2.INTER_NEAREST)
    m = (c.layer == 2) | ((c.layer != 1) & (dep > FAR) & (d[..., 2] > 0.0))
    if c.key == "dash":
        m[int(0.6 * h):] = False
    if not m.any():
        continue
    dd = d[m]
    u = ((0.5 - np.arctan2(dd[:, 1], dd[:, 0]) / (2 * np.pi)) * W).astype(int) % W
    v = ((0.5 - np.arcsin(np.clip(dd[:, 2], -1, 1)) / np.pi) * H).astype(int).clip(0, H - 1)
    col = c.img[m].astype(float) * np.array(gains[c.key])
    np.add.at(acc, (v, u), col); np.add.at(wsum, (v, u), 1)
    print(f"{c.key:10} {m.sum():8,} env pixels")
known = wsum > 0
img = np.where(known[..., None], acc / np.maximum(wsum, 1)[..., None], 0)

# fill the sky from sky / far-scenery pixels only (ground colour must not bleed above the horizon)
# pull-push fill (multi-resolution average of known pixels, then fill holes coarse → fine)
def pull_push(img, known):
    levels = [(img * known[..., None], known.astype(float))]
    while levels[-1][1].shape[0] > 4:
        a, k = levels[-1]
        levels.append((cv2.pyrDown(a), cv2.pyrDown(k)))
    fill = levels[-1][0] / np.maximum(levels[-1][1], 1e-6)[..., None]
    for a, k in reversed(levels[:-1]):
        up = cv2.resize(fill, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
        mine = a / np.maximum(k, 1e-6)[..., None]
        alpha = np.clip(k * 4, 0, 1)[..., None]
        fill = mine * alpha + up * (1 - alpha)
    return fill
up = np.zeros_like(known); up[:H // 2] = True
out = pull_push(img, known & up)
out = np.where(known[..., None], img, out)
# below the horizon (beyond the ground layer): per-direction colour of the outer ring of the refined ground
gm = json.load(open(OUT / "ground/meta.json")); E = gm["ext"]
bev = np.asarray(Image.open(OUT / "ground/bev-refined.png")).astype(np.float32)
n = bev.shape[0]; ii, jj = np.mgrid[0:n, 0:n]
x = E - (ii + 0.5) * 2 * E / n; y = E - (jj + 0.5) * 2 * E / n
ring = np.hypot(x, y) > 0.7 * E
az = ((0.5 - np.arctan2(y, x) / (2 * np.pi)) * W).astype(int) % W
far = np.zeros((W, 3)); cnt = np.zeros(W)
np.add.at(far, az[ring], bev[ring]); np.add.at(cnt, az[ring], 1)
far = pull_push((far / np.maximum(cnt, 1)[:, None])[None], (cnt > 0)[None])[0]
far = cv2.GaussianBlur(far[None].astype(np.float32), (0, 0), 25)[0]
haze = out[H // 2 - 2]                                    # horizon colour of the sky above
rows = np.arange(H // 2, H)
t = np.clip((rows - H // 2) / 12.0, 0, 1)[:, None, None]  # a few rows of haze blend at the horizon
out[H // 2:] = far[None] * t + haze[None] * (1 - t)
out = cv2.GaussianBlur(out.astype(np.float32), (0, 0), 1.0)
Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(VIEWER / "layered/env.jpg", quality=90)
print(f"env: {(wsum > 0)[:H // 2].mean():.0%} of the upper hemisphere seen → {VIEWER / 'layered/env.jpg'}")
