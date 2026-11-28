"""Pipeline L, ground layer: a top-down (BEV) texture of the ground, painted only from pixels the
segmentation calls ground, on a smooth heightfield.

Why: the depth-mesh render smears because every pixel (car wheels, tree trunks) gets stretched across
the ground, and noisy per-pixel depth makes the ground bumpy. Here the ground is one smooth surface and
each BEV texel takes its colour from the camera that sees it at the best resolution (Jacobian of the
projection), mip-filtered, with per-camera gain compensation. Output also carries, per texel, how many
source pixels per metre it had (the "detail map" the refiner uses) and where nothing saw the ground.

    .venv/bin/python tests/layered/ground.py
→ tests/layered/out/ground/{bev.png, quality.npy, cover.png, height.npy, meta.json}
"""
import json
import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from common import CAR, OUT, ROOT, load, points, project

EXT, RES = 16.0, 0.01                  # BEV covers ±16 m at 1 cm/texel
N = int(2 * EXT / RES)
TARGET = 1 / RES                       # texels per metre (100)
o = OUT / "ground"; o.mkdir(parents=True, exist_ok=True)

cams = load()

# ---- 1. heightfield: robust median of ground points per 1 m cell, filled + smoothed
cell = 1.0; G = int(2 * EXT / cell)
acc = [[[] for _ in range(G)] for _ in range(G)]
for c in cams:
    P, lab, v = points(c)
    g = (lab == 1) & (np.linalg.norm(P - c.C, axis=-1) < 14)   # far ground depth is unreliable
    if c.key == "dash":
        g &= v < 0.6
    Q = P[g]
    ij = np.floor((Q[:, :2] + EXT) / cell).astype(int)
    ok = (ij >= 0).all(1) & (ij < G).all(1)
    for (i, j), z in zip(ij[ok][::7], Q[ok][::7, 2]):
        acc[i][j].append(z)
H = np.full((G, G), np.nan)
for i in range(G):
    for j in range(G):
        if len(acc[i][j]) > 30:
            H[i, j] = np.median(acc[i][j])
known = ~np.isnan(H)
# fill unknown cells from the nearest known (then smooth)
idx = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
Hf = H[tuple(idx)]
Hf = ndimage.gaussian_filter(Hf, 1.5)
# keep the patch under/around the car at 0 (cameras are levelled to it) and blend out to measured
xx, yy = np.meshgrid((np.arange(G) + 0.5) * cell - EXT, (np.arange(G) + 0.5) * cell - EXT, indexing="ij")
r = np.hypot(xx / 1.6, yy)
Hf *= np.clip((r - 2.5) / 3.0, 0, 1)
np.save(o / "height.npy", Hf.astype(np.float32))
print(f"heightfield: {known.sum()} measured cells, z range {Hf.min():+.2f}..{Hf.max():+.2f} m")

def height_at(x, y):
    gi = (x + EXT) / cell - 0.5; gj = (y + EXT) / cell - 0.5
    return ndimage.map_coordinates(Hf, [gi, gj], order=1, mode="nearest")

# ---- 2. BEV grid (row = +x forward at the top? keep i → x, j → y; image rows = -x so forward is up)
xs = EXT - (np.arange(N) + 0.5) * RES            # row 0 = +20 m ahead
ys = EXT - (np.arange(N) + 0.5) * RES            # col 0 = +20 m left
X, Y = np.meshgrid(xs, ys, indexing="ij")
Z = height_at(X, Y)
P = np.stack([X, Y, Z], -1).astype(np.float64)
dPx = np.stack([X + RES, Y, height_at(X + RES, Y)], -1)
dPy = np.stack([X, Y + RES, height_at(X, Y + RES)], -1)

def pyramid(img, levels=7):
    L = [img.astype(np.float32)]
    for _ in range(levels - 1):
        L.append(cv2.pyrDown(L[-1]))
    return L

def remap(img, uv):
    h, w = img.shape[:2]
    return cv2.remap(img, (uv[..., 0] * w - 0.5).astype(np.float32), (uv[..., 1] * h - 0.5).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

cols, wts, quals, clss = [], [], [], []
in_car = (np.abs(Y) < CAR["width"] / 2 + 0.05) & (X > CAR["rear"] - 0.05) & (X < CAR["front"] + 0.05)
for c in cams:
    full = np.asarray(ImageOps.exif_transpose(Image.open(ROOT / "photos" / c.file)).convert("RGB"))
    W0 = full.shape[1]
    uv, z = project(c, P)
    inside = (z > 0.1) & (uv > 0.002).all(-1) & (uv < 0.998).all(-1)
    # only ground pixels paint the ground; erode the ground mask so object edges (wheels, trunks) don't bleed
    gmask = (c.layer == 1).astype(np.uint8)
    if c.key == "dash":
        gmask[int(0.6 * gmask.shape[0]):] = 0
    gmask = cv2.erode(gmask, np.ones((7, 7), np.uint8))
    lab = remap(gmask.astype(np.float32), uv) > 0.5
    # loose visibility vs. the camera's own depth: ground point must not be far behind what it saw
    dz = remap(c.depth, uv)
    vis = z < dz * 1.25 + 0.3
    # projection Jacobian → source pixels per metre along the worst direction (stretch)
    ux, _ = project(c, dPx); uy, _ = project(c, dPy)
    px = np.array([W0, full.shape[0]])                                  # uv → full-res pixels
    J = np.stack([(ux - uv) * px, (uy - uv) * px], -1) / RES             # (N,N,2[u,v],2[x,y]) px per metre
    sv = np.linalg.svd(J, compute_uv=False)                            # (N,N,2) descending
    qmin, qmax = sv[..., 1], sv[..., 0]
    ok = inside & lab & vis & ~in_car
    # mip level so the sampled footprint matches one texel along the *sharpest* direction (anti-alias)
    lev = np.clip(np.log2(np.maximum(qmax / TARGET, 1e-6)), 0, 6)
    pyr = pyramid(full)
    l0 = np.floor(lev).astype(int); fr = (lev - l0)[..., None]
    col = np.zeros((N, N, 3), np.float32)
    for L in range(7):
        m = ok & ((l0 == L) | (l0 + 1 == L))
        if not m.any():
            continue
        s = remap(pyr[L], uv)
        wL = np.where(l0 == L, 1 - fr[..., 0], fr[..., 0])[..., None]
        col += np.where(m[..., None], s * wL, 0)
    edge = np.clip(np.minimum(uv, 1 - uv).min(-1) / 0.06, 0, 1)
    w = np.where(ok, np.minimum(qmin, 400.0) ** 4 * edge ** 2, 0.0)
    cols.append(col); wts.append(w); quals.append(np.where(ok, qmin, 0))
    clss.append(cv2.remap(c.seg, (uv[..., 0] * c.seg.shape[1] - 0.5).astype(np.float32),
                (uv[..., 1] * c.seg.shape[0] - 0.5).astype(np.float32), cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE))
    print(f"{c.key:10} ground texels {ok.mean():5.1%}  median px/m {np.median(qmin[ok]) if ok.any() else 0:6.0f}")

cols = np.stack(cols); wts = np.stack(wts); quals = np.stack(quals)

# ---- 3. gain compensation: per-camera RGB gains from overlapping texels (least squares in log space)
nC = len(cams); rows, rhs = [], []
for a in range(nC):
    for b in range(a + 1, nC):
        m = (wts[a] > 0) & (wts[b] > 0)
        if m.sum() < 5000:
            continue
        ra = np.log(np.maximum(cols[a][m].mean(0), 1)); rb = np.log(np.maximum(cols[b][m].mean(0), 1))
        r = np.zeros(nC); r[a], r[b] = 1, -1
        rows.append((r, rb - ra, np.sqrt(m.sum())))
A = np.array([r * s for r, _, s in rows] + [np.ones(nC) * 10]); gains = np.ones((nC, 3))
for ch in range(3):
    bvec = np.array([d[ch] * s for _, d, s in rows] + [0])
    gains[:, ch] = np.exp(np.linalg.lstsq(A, bvec, rcond=None)[0])
for c, g in zip(cams, gains):
    print(f"  gain {c.key:10} {np.round(g, 3)}")
cols *= gains[:, None, None, :]

ws = wts.sum(0)
bev = (cols * wts[..., None]).sum(0) / np.maximum(ws, 1e-30)[..., None]
cover = ws > 0
best = quals.max(0)
best_cam = np.where(cover, np.argmax(wts, 0), -1)
Image.fromarray(np.clip(bev, 0, 255).astype(np.uint8)).save(o / "bev.png")
Image.fromarray((cover * 255).astype(np.uint8)).save(o / "cover.png")
np.save(o / "quality.npy", best.astype(np.float32))
np.save(o / "best_cam.npy", best_cam.astype(np.int8))
cls = np.take_along_axis(np.stack(clss), np.argmax(wts, 0)[None], 0)[0]
np.save(o / "class.npy", np.where(cover, cls, 255).astype(np.uint8))      # ADE id of the ground per texel
json.dump({"ext": EXT, "res": RES, "n": N, "cell": cell, "rows": "+x (forward) at row 0, +y (left) at col 0",
           "gains": {c.key: g.tolist() for c, g in zip(cams, gains)},
           "cams": {c.key: {"C": c.C.tolist(), "R": c.R.tolist(), "ground_fit": c.ground_fit} for c in cams}},
          open(o / "meta.json", "w"), indent=1)
print(f"coverage {cover.mean():.1%} of ±{EXT} m; texels with ≥{TARGET:.0f} px/m (true 2 cm detail): "
      f"{(best >= TARGET).sum() / cover.sum():.1%} of covered")
