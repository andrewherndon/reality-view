"""E1e: lift a view's inpainted pixels to 3D, anchored to the real geometry at the hole edges.

Known depth (viewer depth pass) fixes DA3's scale; the remaining per-pixel mismatch (log ratio) is measured
around the holes and diffused into them, so filled surfaces meet the real ones without a step.
Writes <view_dir>/lift.npz and rebuilds tests/t4/viewer/genfill.{json,bin} from every view lifted so far.

    .venv/bin/python tests/e1/lift.py tests/e1/out/chase chase [seed]
"""
import glob, json, os, pathlib, sys
import numpy as np, cv2
from PIL import Image

VIEWS = {"chase": ([-9.1, 0, 4.5], [0.5, 0, 0.4], 70), "low": ([-6, 3.5, 1.4], [0, 0, 0.6], 70),
         "top": ([0.01, 0, 22], [0, 0, 0], 70), "chase85": ([-9.1, 0, 4.5], [0.5, 0, 0.4], 85)}
D, V = sys.argv[1], sys.argv[2]; SEED = sys.argv[3] if len(sys.argv) > 3 else "0"
STEP, FAR = 2, 150.0
rgb = np.asarray(Image.open(f"{D}/fill-{SEED}.png").convert("RGB"))
H, W = rgb.shape[:2]
dp = np.asarray(Image.open(f"{D}/depth.png").convert("RGB")).astype(np.int64)
Z = (dp[..., 0] * 65536 + dp[..., 1] * 256 + dp[..., 2]) / 1000.0
hole = np.asarray(Image.open(f"{D}/mask.png")) > 127
mono = np.load(f"{D}/mono-{SEED}.npy")
known = ~cv2.dilate(hole.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & (Z > 0.3) & (Z < 1000)

# scale from a band of known pixels around the holes, then a smooth log-ratio correction diffused inward
band = known & cv2.dilate(hole.astype(np.uint8), np.ones((61, 61), np.uint8)).astype(bool)
s = np.median(Z[band] / mono[band])
r = np.where(known, np.log(np.maximum(Z, 1e-3) / (s * mono)), 0.0).astype(np.float32)
w = known.astype(np.float32)
corr = np.zeros_like(r); acc = np.zeros_like(r)
for sig in (96, 32, 8):                              # coarse → fine normalised convolution
    num = cv2.GaussianBlur(r * w, (0, 0), sig); den = cv2.GaussianBlur(w, (0, 0), sig)
    est = num / np.maximum(den, 1e-6); conf = np.clip(den * 4, 0, 1)
    corr = corr * (1 - conf) + est * conf
Zf = np.clip(s * mono * np.exp(corr), 0.5, FAR)
Zf[mono * s > 60] = FAR                             # sky / far background → dome distance
print(f"scale {s:.3f}, band residual median {np.median(np.abs(r[band])):.3f} (log), holes {hole.mean() * 100:.1f} %")

# camera rays (three.js lookAt, vertical fov), depth = camera-space z
eye, tgt, fov = (np.array(x, float) for x in VIEWS[V][:2]) , None, VIEWS[V][2]
eye, tgt = np.array(VIEWS[V][0], float), np.array(VIEWS[V][1], float)
f = tgt - eye; f /= np.linalg.norm(f); rr = np.cross(f, [0, 0, 1]); rr /= np.linalg.norm(rr); up = np.cross(rr, f)
fp = H / 2 / np.tan(np.radians(VIEWS[V][2] / 2))
region = cv2.dilate(hole.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)   # overlap the real mesh a little
ys, xs = np.mgrid[0:H:STEP, 0:W:STEP]
z = Zf[ys, xs]; ok = region[ys, xs]
dirs = f + ((xs + 0.5 - W / 2) / fp)[..., None] * rr - ((ys + 0.5 - H / 2) / fp)[..., None] * up
pull = np.full(z.shape, float(os.environ.get("PULL", "0")))     # PULL: move toward the eye so the layer draws over the mesh it replaces
if os.path.exists(f"{D}/nopull.png"):                            # …except here (e.g. under our own car, which must stay on top)
    pull[(np.asarray(Image.open(f"{D}/nopull.png")) > 127)[ys, xs]] = 0
P = eye + z[..., None] * dirs * (1 - pull[..., None])
C = rgb[ys, xs]
h, w_ = z.shape; g = np.arange(h * w_).reshape(h, w_)
a, b, c, d = g[:-1, :-1].ravel(), g[:-1, 1:].ravel(), g[1:, :-1].ravel(), g[1:, 1:].ravel()
zz, okf = z.ravel(), ok.ravel(); tris = []
for t in (np.stack([a, c, b], 1), np.stack([b, c, d], 1)):
    k = okf[t].all(1) & (zz[t].max(1) / zz[t].min(1) < 1.15)
    tris.append(t[k])
T = np.concatenate(tris)
used = np.unique(T); remap = -np.ones(h * w_, np.int64); remap[used] = np.arange(len(used))
np.savez_compressed(f"{D}/lift.npz", pos=P.reshape(-1, 3)[used].astype(np.float32),
                    col=C.reshape(-1, 3)[used].astype(np.uint8), tri=remap[T].astype(np.uint32))
print(f"{V}: {len(used):,} vertices, {len(T):,} triangles")

# combine every lifted view into the viewer layer
pos, col, tri, base = [], [], [], 0
for p in sorted(glob.glob(str(pathlib.Path(D).parent / "*/lift.npz"))):
    L = np.load(p); pos.append(L["pos"]); col.append(L["col"]); tri.append(L["tri"] + base); base += len(L["pos"])
pos, col, tri = np.concatenate(pos), np.concatenate(col), np.concatenate(tri).astype(np.uint32)
import os
out = os.environ.get("GENFILL_OUT") or pathlib.Path(__file__).resolve().parents[1] / "t4/viewer/genfill"   # pipeline L: tests/t4/viewer/layered/genfill
with open(f"{out}.bin", "wb") as fh:
    fh.write(pos.tobytes()); fh.write(tri.tobytes()); fh.write(col.tobytes())
json.dump({"nv": int(len(pos)), "ni": int(tri.size)}, open(f"{out}.json", "w"))
print(f"genfill: {len(pos):,} vertices from {len(glob.glob(str(pathlib.Path(D).parent / '*/lift.npz')))} view(s)")
