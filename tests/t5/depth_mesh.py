"""T5d: turn per-camera DA3 depth maps into textured surfaces (one mesh per photo), car frame.

Each depth map becomes a grid mesh coloured by its photo. Triangles are dropped where depth jumps
(object edges — so a car isn't stretched into the house behind it), on padding, too far away, or
sliver-thin (grazing). Ego car paint is masked.

    .venv/bin/python tests/t5/depth_mesh.py tests/t5/out/da3_12.npz   → tests/t4/viewer/da3mesh.{bin,json}
"""
import json, pathlib, sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t4"))
from rig import CAMERAS  # noqa: E402

import os
STEP = int(os.environ.get("STEP", "2"))   # grid subsampling
JUMP = 1.07        # max depth ratio inside a triangle
MAX_R = 35.0       # m from car centre

d = np.load(sys.argv[1])
names = [str(n) for n in d["names"]]
E = d["extrinsic"]; R, t = E[:, :, :3], E[:, :, 3]
centers = np.einsum("nji,nj->ni", R, -t)
by_file = {v[0]: v for v in CAMERAS.values()}
idx = [i for i, n in enumerate(names) if n in by_file]
src = centers[idx]; dst = np.array([by_file[names[i]][1:4] for i in idx])
ma, mb = src.mean(0), dst.mean(0); A, B = src - ma, dst - mb
U, S, Vt = np.linalg.svd(B.T @ A / len(A)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
Rm = U @ D @ Vt; s = (S * np.diag(D)).sum() / (A ** 2).sum() * len(A); tm = mb - s * Rm @ ma

pos, col, tri, parts = [], [], [], []
base = 0
for i, n in enumerate(names):
    P = d["points"][i][::STEP, ::STEP]; C = d["colors"][i][::STEP, ::STEP]; Z = d["depth"][i][::STEP, ::STEP]
    H, W = Z.shape
    Pc = (s * (Rm @ P.reshape(-1, 3).T)).T + tm
    c = C.reshape(-1, 3).astype(int)
    ok = ~(c == 255).all(1) & ~(c < 6).all(1)                                   # padding (white or black)
    ok &= ~((c[:, 0] > 90) & (c[:, 0] > 1.6 * c[:, 1]) & (c[:, 0] > 1.6 * c[:, 2]))  # own red paint
    ok &= np.hypot(Pc[:, 0], Pc[:, 1]) < MAX_R
    ok &= Pc[:, 2] > -0.5
    if n == "dash-wide.jpg":
        ok &= (np.arange(H * W) // W) < 0.6 * H                                 # hood + dashboard
    z = Z.reshape(-1)
    g = np.arange(H * W).reshape(H, W)
    a, b, c_, e = g[:-1, :-1].ravel(), g[:-1, 1:].ravel(), g[1:, :-1].ravel(), g[1:, 1:].ravel()
    faces = []
    for f in (np.stack([a, c_, b], 1), np.stack([b, c_, e], 1)):
        zz = z[f]
        keep = ok[f].all(1) & (zz.max(1) / np.maximum(zz.min(1), 1e-6) < JUMP)
        faces.append(f[keep])
    f = np.concatenate(faces)
    parts.append({"name": n, "first": sum(x.size for x in tri), "count": f.size})
    pos.append(Pc.astype(np.float32)); col.append(C.reshape(-1, 3).astype(np.uint8)); tri.append(f + base)
    base += H * W
    print(f"{n:38} {len(f):7,} triangles")

pos, col, tri = np.concatenate(pos), np.concatenate(col), np.concatenate(tri).astype(np.uint32)
out = HERE.parents[0] / "t4/viewer/da3mesh"
with open(f"{out}.bin", "wb") as fh:
    fh.write(pos.tobytes()); fh.write(tri.tobytes()); fh.write(col.tobytes())
json.dump({"nv": int(len(pos)), "ni": int(tri.size), "parts": parts}, open(f"{out}.json", "w"), indent=1)
print(f"{len(pos):,} vertices, {tri.size // 3:,} triangles → {out}.bin ({(pos.nbytes + tri.nbytes + col.nbytes) / 1e6:.0f} MB)")
