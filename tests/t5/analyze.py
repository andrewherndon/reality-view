"""T5: align VGGT's reconstruction to the car frame, compare poses with the estimated rig, export
the coloured point cloud for the 3D viewer.

    .venv/bin/python tests/t5/analyze.py tests/t5/out/rig9.npz
"""
import json, math, pathlib, sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t4"))
from rig import CAMERAS  # noqa: E402

d = np.load(sys.argv[1])
names = [str(n) for n in d["names"]]
E = d["extrinsic"]                                    # world->camera [R|t], OpenCV axes, world = first camera
R, t = E[:, :, :3], E[:, :, 3]
centers = np.einsum("nji,nj->ni", R, -t)              # C = -R^T t
fwd_v = R[:, 2, :]                                    # camera z axis in VGGT world

by_file = {v[0]: (k, v) for k, v in CAMERAS.items()}
rig_idx = [i for i, n in enumerate(names) if n in by_file]
src = centers[rig_idx]
dst = np.array([by_file[names[i]][1][1:4] for i in rig_idx])


def umeyama(a, b):
    """Similarity s, R, t minimising |s R a + t - b|."""
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    U, S, Vt = np.linalg.svd(B.T @ A / len(a))
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    Rm = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (A ** 2).sum() * len(a)
    return s, Rm, mb - s * Rm @ ma


s, Rm, tm = umeyama(src, dst)
to_car = lambda p: (s * (Rm @ p.T)).T + tm
res = np.linalg.norm(to_car(src) - dst, axis=1)
print(f"{sys.argv[1]}: scale {s:.3f} m/unit, pose residual mean {res.mean():.2f} m, max {res.max():.2f} m")
print(f"{'camera':30} {'est pos (m)':>22} {'vggt pos (m)':>22}  {'err':>5}  {'yaw est/vggt':>13}  {'pitch est/vggt':>14}")
for j, i in enumerate(rig_idx):
    k, v = by_file[names[i]]
    p = to_car(centers[i:i + 1])[0]
    f = Rm @ fwd_v[i]
    yaw, pitch = math.degrees(math.atan2(f[1], f[0])), math.degrees(math.asin(np.clip(f[2], -1, 1)))
    print(f"{names[i]:30} {str(np.round(dst[j], 2)):>22} {str(np.round(p, 2)):>22}  {res[j]:5.2f}  {v[4]:5.0f}/{yaw:5.0f}  {v[5]:6.0f}/{pitch:6.0f}")
for i, n in enumerate(names):
    if n not in by_file:
        p = to_car(centers[i:i + 1])[0]
        print(f"{n:30} (context) vggt pos {np.round(p, 2)}")

# point cloud: confident pixels only, not the white padding
pts = d["points"].reshape(-1, 3); col = d["colors"].reshape(-1, 3); conf = d["depth_conf"].reshape(-1)
pad = (col == 255).all(1)
keep = (~pad) & (conf > np.percentile(conf[~pad], 35))
P = to_car(pts[keep]); C = col[keep]
near = np.linalg.norm(P[:, :2], axis=1) < 40
P, C = P[near], C[near]
print(f"points kept: {len(P):,} of {len(pts):,}")
out = pathlib.Path(sys.argv[1]).with_suffix("")
np.concatenate([P.astype(np.float32).ravel().view(np.uint8), C.astype(np.uint8).ravel()]).tofile(f"{out}-cloud.bin")
json.dump({"n": int(len(P)), "scale": float(s), "residual_mean_m": float(res.mean())}, open(f"{out}-cloud.json", "w"))
print("wrote", f"{out}-cloud.bin")
