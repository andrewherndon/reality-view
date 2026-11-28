"""Pipeline L, ground refinement without a generator: detail transfer from the car's own near field.

The ground right next to the car is seen by every camera at high resolution (hundreds of px/m), in any
environment. Farther out the low cameras only see it stretched. Per ground class (grass, earth, pavement…)
the sharp near-field texels are the exemplar of what this material looks like *here*. For every texel:
  low frequencies  = what the cameras saw, blurred only to the scale they really resolved there
                     (σ from the per-texel source px/m; unseen ground: smooth pull-push of neighbours)
  high frequencies = band-matched detail quilted from near-field patches of the same class, luminance-
                     scaled to the local brightness
Texels that were seen sharply (≥ 50 px/m) are kept as photographed. Nothing new is invented: every
pixel's colour comes from the cameras, every bit of texture from real ground of the same kind nearby.
In a live system this is a detail-texture shader plus a periodically refreshed exemplar atlas.

    .venv/bin/python tests/layered/detail.py   → tests/layered/out/ground/bev-refined.png
"""
import json, time
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from common import OUT

g = OUT / "ground"
t0 = time.time()
bev = np.asarray(Image.open(g / "bev.png")).astype(np.float32)
cover = np.asarray(Image.open(g / "cover.png")) > 0
q = np.load(g / "quality.npy"); cls = np.load(g / "class.npy")
# ADE ground classes → materials (sidewalk/floor/road are all pavement; field = grass; sand/path/track/land = soil)
MAT = {6: 6, 11: 6, 3: 6, 9: 9, 29: 9, 13: 13, 46: 13, 52: 13, 91: 13, 94: 13, 255: 255}
cls = np.vectorize(lambda v: MAT.get(int(v), 13))(cls).astype(np.uint8)
meta = json.load(open(g / "meta.json")); TARGET = 1 / meta["res"]; N = bev.shape[0]
rng = np.random.default_rng(0)

# 1. trust: grazing slivers (< 6 px/m) are treated as unseen; texels seen sharply are kept
seen = cover & (q >= 6)
seen = ndimage.binary_opening(seen, iterations=2)
# fill = within 6 m of seen ground (the rest of ±20 m is under buildings / beyond what any view shows)
near = ndimage.distance_transform_edt(~seen) * meta["res"] < 6.0
cls_f = cls.copy(); cls_f[~seen] = 255
idx = ndimage.distance_transform_edt(cls_f == 255, return_distances=False, return_indices=True)
cls_f = cls_f[tuple(idx)]                               # every texel gets the nearest seen ground class

# 2. low frequencies: spatially varying blur σ = texels per source pixel (worst direction)
# the photos are softer than the geometry allows (lens edge, phone denoising): effective σ ≈ 3× geometric
sig = np.clip(3 * TARGET / np.maximum(q, 1e-3), 0.5, 24.0)
sig[~seen] = 24.0
levels = [0.5, 1, 2, 4, 8, 16, 32]
def pull_push(img, known):
    lv = [(img * known[..., None], known.astype(np.float32))]
    while lv[-1][1].shape[0] > 4:
        a, k = lv[-1]; lv.append((cv2.pyrDown(a), cv2.pyrDown(k)))
    f = lv[-1][0] / np.maximum(lv[-1][1], 1e-6)[..., None]
    for a, k in reversed(lv[:-1]):
        up = cv2.resize(f, (a.shape[1], a.shape[0]))
        al = np.clip(k * 4, 0, 1)[..., None]
        f = a / np.maximum(k, 1e-6)[..., None] * al + up * (1 - al)
    return f
# unseen ground: colour diffused from seen ground of the same class only (no grass/concrete mud)
base = bev.copy()
for c_id in np.unique(cls_f):
    m = cls_f == c_id
    src = seen & (cls == c_id)
    if src.sum() < 500:
        src = seen
    base = np.where((m & ~seen)[..., None], pull_push(bev, src), base)
blurs = [cv2.GaussianBlur(base, (0, 0), s) for s in levels]
li = np.interp(np.log2(sig), np.log2(levels), np.arange(len(levels)))
i0 = np.floor(li).astype(int).clip(0, len(levels) - 2); fr = (li - i0)[..., None]
low = np.zeros_like(base)
for k in range(len(levels) - 1):
    m = (i0 == k)[..., None]
    low += np.where(m, blurs[k] * (1 - fr) + blurs[k + 1] * fr, 0)

# 3. high frequencies: per class, quilt patches from sharp near-field texels (band above σ)
P, STEP = 96, 48                                        # patch size / stride (feathered overlap)
win = np.outer(np.hanning(P), np.hanning(P)).astype(np.float32) + 1e-3
lum = lambda im: im.mean(-1, keepdims=True) + 1.0
detail_by_level = {}
for c_id in np.unique(cls_f):
    for thr in (3.0, 2.0, 1.3):                          # relax sharpness for this class; never borrow another material
        ex_mask = ndimage.binary_erosion(seen & (q >= thr * TARGET) & (cls == c_id), iterations=8)
        if ex_mask.sum() >= 4 * P * P:
            break
    ys, xs = np.nonzero(ex_mask[P // 2:-P // 2:8, P // 2:-P // 2:8]); ys = ys * 8; xs = xs * 8
    ok = ex_mask[ys + P // 2, xs + P // 2] & ex_mask[ys, xs] & ex_mask[ys + P - 1, xs + P - 1] & \
         ex_mask[ys, xs + P - 1] & ex_mask[ys + P - 1, xs]
    ys, xs = ys[ok], xs[ok]
    if len(ys) == 0:
        continue
    tgt = (cls_f == c_id) & (sig > 0.9)
    if not tgt.any():
        continue
    acc = np.zeros((N, N, 3), np.float32); wsum = np.zeros((N, N, 1), np.float32)
    cover_t = ndimage.binary_dilation(tgt, iterations=P // 2)       # every target texel inside some patch
    rows, cols_ = np.nonzero(cover_t[::STEP, ::STEP])
    for r, cc in zip(rows * STEP, cols_ * STEP):
        r, cc = r + rng.integers(-STEP // 2, STEP // 2), cc + rng.integers(-STEP // 2, STEP // 2)   # jitter: no grid
        r0, c0 = max(min(r - P // 2, N - P), 0), max(min(cc - P // 2, N - P), 0)
        k = rng.integers(len(ys)); y, x = ys[k], xs[k]
        patch = bev[y:y + P, x:x + P]
        if rng.random() < 0.5: patch = patch[:, ::-1]
        patch = np.rot90(patch, rng.integers(4))
        acc[r0:r0 + P, c0:c0 + P] += patch * win[..., None]; wsum[r0:r0 + P, c0:c0 + P] += win[..., None]
    quilt = acc / np.maximum(wsum, 1e-6)
    has = (wsum[..., 0] > 0.05) & tgt
    detail_by_level[int(c_id)] = (quilt, has)
    print(f"class {int(c_id):3}: {len(ys):6} exemplar patches (texels ≥{thr:.1f}× target px/m), {has.mean():.1%} of the map")

# detail band for each texel: quilt − blur(quilt, σ), normalised by the quilt's own local luminance,
# re-scaled to the target's luminance (so dark shade under trees gets dark detail)
detail = np.zeros_like(base); dmask = np.zeros((N, N), bool)
for c_id, (quilt, has) in detail_by_level.items():
    qb = [cv2.GaussianBlur(quilt, (0, 0), s) for s in levels]
    hp = np.zeros_like(quilt); qlow = np.zeros_like(quilt)
    for k in range(len(levels) - 1):
        m = (i0 == k)[..., None]
        bl = qb[k] * (1 - fr) + qb[k + 1] * fr
        hp += np.where(m, quilt - bl, 0); qlow += np.where(m, bl, 0)
    hp *= 1.5 * lum(low) / lum(qlow)                     # 1.5: overlap-averaging of patches loses contrast
    detail = np.where(has[..., None], hp, detail); dmask |= has

# 4. compose: keep originals where seen sharply, low + detail elsewhere
keep = np.clip((q - 1.5 * TARGET) / (0.5 * TARGET), 0, 1)[..., None] * seen[..., None]
synth = low + detail
out = keep * bev + (1 - keep) * synth
valid = np.ones_like(seen)                              # fill all of ±20 m (unseen: class colour + detail)
outv = np.where(valid[..., None], out, (28, 30, 36))
Image.fromarray(np.clip(outv, 0, 255).astype(np.uint8)).save(g / "bev-refined.png")
np.save(g / "refined_valid.npy", valid)
print(f"done in {time.time() - t0:.1f} s (numpy, Mac); seen {seen.mean():.1%}, filled {(valid & ~seen).mean():.1%} of ±{meta['ext']:.0f} m")
