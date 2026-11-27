"""T5b: per-camera depth + ground-plane self-calibration.

VGGT's global poses fail on these low-overlap photos, but each photo's depth map is usable. For each
camera: fit the ground plane in its depth (RANSAC on the lower image), which gives the camera's true
pitch/roll and its height in VGGT units → metric scale from the known mount height. Yaw and position
come from the rig. Exports one metric, ground-aligned point cloud for the viewer.

    .venv/bin/python tests/t5/ground_fit.py tests/t5/out/rig9.npz
"""
import json, math, pathlib, sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t4"))
from rig import CAMERAS  # noqa: E402

d = np.load(sys.argv[1])
names = [str(n) for n in d["names"]]
by_file = {v[0]: (k, v) for k, v in CAMERAS.items()}
rng = np.random.default_rng(0)
allP, allC, report = [], [], {}

for i, n in enumerate(names):
    if n not in by_file:
        continue
    key, (_, x, y, z, yaw, pitch_est) = by_file[n]
    depth, conf, col = d["depth"][i], d["depth_conf"][i], d["colors"][i]
    K = d["intrinsic"][i]
    H, W = depth.shape
    jj, ii = np.mgrid[0:H, 0:W]
    valid = ~(col == 255).all(-1) & (conf > np.percentile(conf, 30))
    rows = np.where(valid.any(1))[0]; top, bot = rows.min(), rows.max()      # image area inside the padding
    if key == "dash":                             # lower part is hood + dashboard, not scene
        valid &= jj < top + 0.62 * (bot - top)
    pc = np.stack([(ii - K[0, 2]) / K[0, 0] * depth, (jj - K[1, 2]) / K[1, 1] * depth, depth], -1)

    # RANSAC plane on the lower 45% of the photo (mostly ground)
    cand = valid & (jj > top + 0.55 * (bot - top))
    G = pc[cand]
    best, best_in = None, 0
    for _ in range(400):
        a, b, c = G[rng.choice(len(G), 3, replace=False)]
        nrm = np.cross(b - a, c - a); L = np.linalg.norm(nrm)
        if L < 1e-9:
            continue
        nrm /= L; dist = abs((G - a) @ nrm)
        thr = 0.02 * np.median(G[:, 2])
        inl = (dist < thr).sum()
        if inl > best_in:
            best_in, best = inl, (nrm, a)
    nrm, a = best
    up = nrm if (a @ nrm) < 0 else -nrm           # plane normal pointing from the ground towards the camera
    h_units = abs(a @ nrm)                        # camera height above ground, VGGT units
    scale = z / h_units                           # metres per unit from the known mount height
    if key == "dash":                             # little ground in view: trust the horizon tilt, borrow scale
        p_ = math.radians(pitch_est); up = np.array([0, -math.cos(p_), math.sin(p_)])
        scale = float(np.median([r["scale_m_per_unit"] for r in report.values()]))
    pitch = math.degrees(math.asin(np.clip(up[2], -1, 1)))     # forward (0,0,1) vs horizon
    # camera→car rotation: camera's horizontal forward → yaw, its up → +z
    f = np.array([0, 0, 1.0]); hf = f - (f @ up) * up; hf /= np.linalg.norm(hf); left = np.cross(up, hf)
    yr = math.radians(yaw)
    Rw = np.stack([[math.cos(yr), math.sin(yr), 0], [-math.sin(yr), math.cos(yr), 0], [0, 0, 1]], 1)
    R = Rw @ np.stack([hf, left, up], 0)
    roll = math.degrees(math.atan2(-up[0], -up[1]))
    P = (R @ (pc[valid] * scale).T).T + np.array([x, y, z])
    keep = np.linalg.norm(P[:, :2], axis=1) < 30
    allP.append(P[keep]); allC.append(col[valid][keep])
    report[key] = {"pitch_horizon": pitch_est, "pitch_ground": round(pitch, 1), "roll": round(roll, 1),
                   "inliers": round(best_in / len(G), 2), "scale_m_per_unit": round(scale, 3)}
    print(f"{key:11} pitch horizon {pitch_est:4}°  ground-fit {pitch:6.1f}°  roll {roll:5.1f}°  "
          f"ground inliers {best_in / len(G):4.0%}  scale {scale:.2f} m/unit")

P = np.concatenate(allP); C = np.concatenate(allC)
out = pathlib.Path(sys.argv[1]).with_name("fit9")
np.concatenate([P.astype(np.float32).ravel().view(np.uint8), C.astype(np.uint8).ravel()]).tofile(f"{out}-cloud.bin")
json.dump({"n": int(len(P)), "cameras": report}, open(f"{out}-cloud.json", "w"), indent=1)
print(f"points: {len(P):,} → {out}-cloud.bin")
