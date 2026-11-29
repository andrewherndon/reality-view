"""AV2 → chase-view VIDEO clip (A-style render per frame), for temporal / low-latency work in the viewer.

Every STRIDE-th frame of a drive log: 7 ring cameras → DA3 depth (known poses, lidar-scaled per camera) → per-camera
depth meshes → nvdiffrast render at the chase camera (9.1 m behind, 4.5 m up, rigid to the car) →
frames/NNNN_in.png (holes black), NNNN_hole.png, NNNN_depth.npy (chase camera z), poses.json (city_from_ego per
frame, for warping between frames). The ego car itself is not drawn (AV2's car is an SUV, not ours).

    python av2_clip.py <split> <log_id> <out_dir> [n_frames] [stride] [first_index]
"""
import io, json, os, subprocess, sys, time
import numpy as np, pandas as pd, torch, cv2
import nvdiffrast.torch as dr
from PIL import Image
from scipy.spatial.transform import Rotation
from depth_anything_3.api import DepthAnything3

split, log, out = sys.argv[1:4]
NF = int(sys.argv[4]) if len(sys.argv) > 4 else 60
STRIDE = int(sys.argv[5]) if len(sys.argv) > 5 else 2
FIRST = int(sys.argv[6]) if len(sys.argv) > 6 else 20
S3 = f"s3://argoverse/datasets/av2/sensor/{split}/{log}/"
CAMS = ["ring_front_center", "ring_front_left", "ring_front_right", "ring_side_left", "ring_side_right",
        "ring_rear_left", "ring_rear_right"]
W, H, FOV, CAR_X = 1280, 720, 70.0, 1.4
os.makedirs(f"{out}/frames", exist_ok=True)

def s3cat(key):
    return subprocess.run(["aws", "s3", "cp", "--no-sign-request", S3 + key, "-"], capture_output=True, check=True).stdout
def ls(prefix, suf):
    return np.array(sorted(int(l.split()[-1][:-len(suf)]) for l in subprocess.run(
        ["aws", "s3", "ls", "--no-sign-request", S3 + prefix], capture_output=True, text=True).stdout.splitlines()
        if l.endswith(suf)))
def se3(qw, qx, qy, qz, tx, ty, tz):
    M = np.eye(4); M[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix(); M[:3, 3] = [tx, ty, tz]; return M
def nearest(arr, t): return int(arr[np.argmin(np.abs(arr - t))])

intr = pd.read_feather(io.BytesIO(s3cat("calibration/intrinsics.feather"))).set_index("sensor_name")
extr = pd.read_feather(io.BytesIO(s3cat("calibration/egovehicle_SE3_sensor.feather"))).set_index("sensor_name")
poses = pd.read_feather(io.BytesIO(s3cat("city_SE3_egovehicle.feather"))).sort_values("timestamp_ns")
pt = poses.timestamp_ns.to_numpy()
def city_from_ego(t):
    r = poses.iloc[int(np.argmin(np.abs(pt - t)))]; return se3(r.qw, r.qx, r.qy, r.qz, r.tx_m, r.ty_m, r.tz_m)
ego_from_cam = {c: se3(*extr.loc[c][["qw", "qx", "qy", "qz", "tx_m", "ty_m", "tz_m"]]) for c in CAMS}
Kraw = {c: np.array([[intr.loc[c].fx_px, 0, intr.loc[c].cx_px], [0, intr.loc[c].fy_px, intr.loc[c].cy_px], [0, 0, 1.0]]) for c in CAMS}
cam_ts = {c: ls(f"sensors/cameras/{c}/", ".jpg") for c in CAMS}
lidar_ts = ls("sensors/lidar/", ".feather")

eye = np.array([-9.1 + CAR_X, 0, 4.5]); tgt = np.array([0.5 + CAR_X, 0, 0.4])
f = tgt - eye; f /= np.linalg.norm(f); rr = np.cross(f, [0, 0, 1.0]); rr /= np.linalg.norm(rr); up = np.cross(rr, f)
Rch = np.stack([rr, -up, f], 1)
fl = H / 2 / np.tan(np.radians(FOV / 2)); Kch = np.array([[fl, 0, W / 2], [0, fl, H / 2], [0, 0, 1.0]])
w2c = np.eye(4); w2c[:3, :3] = Rch.T; w2c[:3, 3] = -Rch.T @ eye
n_, f_ = 0.1, 300.0
P = np.array([[2 * fl / W, 0, 0, 0], [0, 2 * fl / H, 0, 0], [0, 0, (f_ + n_) / (f_ - n_), -2 * f_ * n_ / (f_ - n_)], [0, 0, 1, 0]])
mvp = torch.tensor(P @ w2c, dtype=torch.float32, device="cuda")

model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE").to("cuda")
ctx = dr.RasterizeCudaContext()
T0 = cam_ts[CAMS[0]]
idx = [FIRST + i * STRIDE for i in range(NF) if FIRST + i * STRIDE < len(T0)]
meta = {"log": log, "W": W, "H": H, "fov": FOV, "eye_ego": eye.tolist(), "R_c2ego": Rch.tolist(), "frames": []}
t_start = time.time()
for j, fi in enumerate(idx):
    t = int(T0[fi])
    imgs = [np.asarray(Image.open(io.BytesIO(s3cat(f"sensors/cameras/{c}/{nearest(cam_ts[c], t)}.jpg"))).convert("RGB")) for c in CAMS]
    E = [np.linalg.inv(ego_from_cam[c]) for c in CAMS]
    paths = []
    for k, im in enumerate(imgs):
        p = f"/tmp/clip_{k}.jpg"; Image.fromarray(im).save(p, quality=95); paths.append(p)
    pred = model.inference(paths, extrinsics=np.stack(E).astype(np.float32),
                           intrinsics=np.stack([Kraw[c] for c in CAMS]).astype(np.float32), process_res=756)
    depth, Kp = pred.depth.copy(), pred.intrinsics
    L = pd.read_feather(io.BytesIO(s3cat(f"sensors/lidar/{nearest(lidar_ts, t)}.feather")))[["x", "y", "z"]].to_numpy()
    zbest = torch.full((H, W), 1e9, device="cuda"); layers = []
    for k, c in enumerate(CAMS):
        pc = L @ E[k][:3, :3].T + E[k][:3, 3]; z = pc[:, 2]; ok = z > 1
        uv = pc[ok, :2] / z[ok, None] @ Kp[k][:2, :2].T + Kp[k][:2, 2]; h, w = depth[k].shape
        inb = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        depth[k] *= np.median(z[ok][inb] / depth[k][uv[inb, 1].astype(int), uv[inb, 0].astype(int)])
        d = depth[k]; K = Kp[k]
        jj, ii = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
        pcm = np.stack([(ii - K[0, 2]) / K[0, 0] * d, (jj - K[1, 2]) / K[1, 1] * d, d], -1).reshape(-1, 3)
        Pw = pcm @ ego_from_cam[c][:3, :3].T + ego_from_cam[c][:3, 3]
        egob = (Pw[:, 0] > -1.2) & (Pw[:, 0] < 4.2) & (np.abs(Pw[:, 1]) < 1.15) & (Pw[:, 2] < 2.0)
        g = np.arange(h * w).reshape(h, w)
        a, b, c_, e = g[:-1, :-1].ravel(), g[:-1, 1:].ravel(), g[1:, :-1].ravel(), g[1:, 1:].ravel()
        zz_ = d.ravel(); faces = []
        for fc in (np.stack([a, c_, b], 1), np.stack([b, c_, e], 1)):
            zz = zz_[fc]; faces.append(fc[(zz.max(1) / np.maximum(zz.min(1), 1e-6) < 1.07) & ~egob[fc].any(1) & (zz.max(1) < 80)])
        V = torch.tensor(np.c_[Pw, np.ones(len(Pw))], dtype=torch.float32, device="cuda")
        F = torch.tensor(np.concatenate(faces), dtype=torch.int32, device="cuda")
        UV = torch.tensor(np.stack([ii.ravel() / w, jj.ravel() / h], 1), dtype=torch.float32, device="cuda")
        tex = torch.tensor(cv2.resize(imgs[k], (w * 2, h * 2), interpolation=cv2.INTER_AREA), dtype=torch.float32, device="cuda")[None].contiguous() / 255
        clip = (V @ mvp.T)[None]
        rast, _ = dr.rasterize(ctx, clip, F, (H, W))
        uvi, _ = dr.interpolate(UV[None], rast, F)
        zc, _ = dr.interpolate(clip[..., 3:4].contiguous(), rast, F)
        col = dr.texture(tex, uvi.contiguous(), filter_mode="linear")[0]
        hit = rast[0, ..., 3] > 0; zk = torch.where(hit, zc[0, ..., 0], torch.full_like(zc[0, ..., 0], 1e9))
        layers.append((zk, col, hit)); zbest = torch.minimum(zbest, zk)
    acc = torch.zeros(H, W, 3, device="cuda"); ws = torch.zeros(H, W, 1, device="cuda")
    for zk, col, hit in layers:
        wk = (hit & (zk < zbest * 1.05 + 0.1)).float()[..., None]; acc += col * wk; ws += wk
    hole = (ws[..., 0] == 0).cpu().numpy()
    rgb = ((acc / ws.clamp(min=1)).cpu().numpy() * 255).astype(np.uint8); rgb[hole] = 0
    Image.fromarray(rgb).save(f"{out}/frames/{j:04d}_in.png")
    Image.fromarray((hole * 255).astype(np.uint8)).save(f"{out}/frames/{j:04d}_hole.png")
    np.save(f"{out}/frames/{j:04d}_depth.npy", np.where(hole, 0, zbest.cpu().numpy()).astype(np.float16))
    meta["frames"].append({"i": j, "t_ns": t, "city_from_ego": city_from_ego(t).tolist(), "holes": float(hole.mean())})
    json.dump(meta, open(f"{out}/poses.json", "w"))
    print(f"frame {j + 1}/{len(idx)}: holes {hole.mean():.0%}, {(time.time() - t_start) / (j + 1):.1f} s/frame", flush=True)
print("done")
