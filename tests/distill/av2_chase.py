"""Distillation data, step 1 (GPU): Argoverse 2 drive log → A-style chase render, the student's input.

For one timestamp: the 7 ring cameras (public S3, no sign-up) + calibration → DA3 depth with AV2's known poses (metric)
→ per-camera depth meshes cut at depth jumps (as A) → rasterised at the chase camera with nvdiffrast, each camera
textured by its full photo, cameras blended by depth-consistency and distance → color.png (holes magenta),
depth.png (mm packed, as the viewer's depthpass), and a GEN3C npz (key frame 0 = front camera photo).

    python av2_chase.py <log_id> <out_dir> [frame_index]
"""
import io, json, os, subprocess, sys
import numpy as np, pandas as pd, torch, cv2
import nvdiffrast.torch as dr
from PIL import Image
from scipy.spatial.transform import Rotation
from depth_anything_3.api import DepthAnything3

log, out = sys.argv[1], sys.argv[2]; fi = int(sys.argv[3]) if len(sys.argv) > 3 else 60
os.makedirs(out, exist_ok=True)
S3 = f"s3://argoverse/datasets/av2/sensor/val/{log}/"
CAMS = ["ring_front_center", "ring_front_left", "ring_front_right", "ring_side_left", "ring_side_right",
        "ring_rear_left", "ring_rear_right"]
W, H, FOV = 1280, 704, 70.0
CAR_X = 1.4                                    # AV2 ego origin is the rear axle; car centre ~1.4 m ahead

def s3cat(key):
    return subprocess.run(["aws", "s3", "cp", "--no-sign-request", S3 + key, "-"], capture_output=True, check=True).stdout

intr = pd.read_feather(io.BytesIO(s3cat("calibration/intrinsics.feather"))).set_index("sensor_name")
extr = pd.read_feather(io.BytesIO(s3cat("calibration/egovehicle_SE3_sensor.feather"))).set_index("sensor_name")
ls = lambda c: sorted(int(l.split()[-1][:-4]) for l in subprocess.run(
    ["aws", "s3", "ls", "--no-sign-request", S3 + f"sensors/cameras/{c}/"], capture_output=True, text=True).stdout.splitlines())
t_ref = ls(CAMS[0])[fi]
imgs, Ks, E = [], [], []
for c in CAMS:
    ts = ls(c); t = min(ts, key=lambda x: abs(x - t_ref))
    im = np.asarray(Image.open(io.BytesIO(s3cat(f"sensors/cameras/{c}/{t}.jpg"))).convert("RGB"))
    imgs.append(im)
    r = intr.loc[c]; Ks.append(np.array([[r.fx_px, 0, r.cx_px], [0, r.fy_px, r.cy_px], [0, 0, 1.0]]))
    e = extr.loc[c]; Rm = Rotation.from_quat([e.qx, e.qy, e.qz, e.qw]).as_matrix()   # sensor → ego
    M = np.eye(4); M[:3, :3] = Rm; M[:3, 3] = [e.tx_m, e.ty_m, e.tz_m]
    E.append(np.linalg.inv(M))                                                         # ego → camera (w2c)
print("t_ref", t_ref, [im.shape for im in imgs])

# ---- DA3 with known poses → metric depth in the ego frame
m = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE").to("cuda")
paths = []
for k, im in enumerate(imgs):
    p = f"{out}/cam{k}.jpg"; Image.fromarray(im).save(p, quality=95); paths.append(p)
pred = m.inference(paths, extrinsics=np.stack(E).astype(np.float32), intrinsics=np.stack(Ks).astype(np.float32),
                   process_res=756)
del m; torch.cuda.empty_cache()
depth, Kp = pred.depth, pred.intrinsics                                               # (N,h,w), processed intrinsics
# metric check/correction with the lidar sweep (training data only — the live rig has no lidar): per camera,
# median ratio lidar depth / DA3 depth at projected lidar points
lt = min((int(l.split()[-1][:-8]) for l in subprocess.run(["aws", "s3", "ls", "--no-sign-request", S3 + "sensors/lidar/"],
         capture_output=True, text=True).stdout.splitlines()), key=lambda x: abs(x - t_ref))
L = pd.read_feather(io.BytesIO(s3cat(f"sensors/lidar/{lt}.feather")))[["x", "y", "z"]].to_numpy()
scales = []
for k in range(len(CAMS)):
    pc = L @ E[k][:3, :3].T + E[k][:3, 3]; z = pc[:, 2]; ok = z > 1
    uv = pc[ok, :2] / z[ok, None] @ Kp[k][:2, :2].T + Kp[k][:2, 2]
    h, w = depth[k].shape; inb = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    dd = depth[k][uv[inb, 1].astype(int), uv[inb, 0].astype(int)]
    r = z[ok][inb] / dd; scales.append(float(np.median(r)))
    print(f"{CAMS[k]:18} lidar/DA3 depth ratio median {np.median(r):.3f}  IQR {np.percentile(r,25):.2f}-{np.percentile(r,75):.2f}  ({inb.sum()} pts)")
if os.environ.get("LIDAR_SCALE", "1") == "1":
    depth = depth * np.array(scales)[:, None, None]

# ---- chase camera (ego frame: x fwd, y left, z up)
eye = np.array([-9.1 + CAR_X, 0, 4.5]); tgt = np.array([0.5 + CAR_X, 0, 0.4])
f = tgt - eye; f /= np.linalg.norm(f); rr = np.cross(f, [0, 0, 1.0]); rr /= np.linalg.norm(rr); up = np.cross(rr, f)
Rch = np.stack([rr, -up, f], 1)                                                       # OpenCV cam → ego
fl = H / 2 / np.tan(np.radians(FOV / 2)); Kch = np.array([[fl, 0, W / 2], [0, fl, H / 2], [0, 0, 1.0]])
w2c_ch = np.eye(4); w2c_ch[:3, :3] = Rch.T; w2c_ch[:3, 3] = -Rch.T @ eye
n, fa = 0.1, 300.0
P = np.array([[2 * Kch[0, 0] / W, 0, 1 - 2 * Kch[0, 2] / W, 0], [0, 2 * Kch[1, 1] / H, 1 - 2 * Kch[1, 2] / H, 0],
              [0, 0, (fa + n) / (fa - n), -2 * fa * n / (fa - n)], [0, 0, 1, 0]])
# nvdiffrast row 0 = clip y -1: OpenCV y-down maps directly (no flip)
mvp = torch.tensor(P @ w2c_ch, dtype=torch.float32, device="cuda")

ctx = dr.RasterizeCudaContext()
acc = torch.zeros(H, W, 3, device="cuda"); wsum = torch.zeros(H, W, 1, device="cuda")
zbest = torch.full((H, W), 1e9, device="cuda"); layers = []
for k in range(len(CAMS)):
    d = depth[k]; h, w = d.shape; K = Kp[k]
    jj, ii = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    pc = np.stack([(ii - K[0, 2]) / K[0, 0] * d, (jj - K[1, 2]) / K[1, 1] * d, d], -1).reshape(-1, 3)
    c2w = np.linalg.inv(E[k]); Pw = pc @ c2w[:3, :3].T + c2w[:3, 3]
    ego = (Pw[:, 0] > -1.2) & (Pw[:, 0] < 4.2) & (np.abs(Pw[:, 1]) < 1.15) & (Pw[:, 2] < 2.0)   # own car body
    g = np.arange(h * w).reshape(h, w)
    a, b, c_, e = g[:-1, :-1].ravel(), g[:-1, 1:].ravel(), g[1:, :-1].ravel(), g[1:, 1:].ravel()
    z = d.ravel(); faces = []
    for fc in (np.stack([a, c_, b], 1), np.stack([b, c_, e], 1)):
        zz = z[fc]; keep = (zz.max(1) / np.maximum(zz.min(1), 1e-6) < 1.07) & ~ego[fc].any(1) & (zz.max(1) < 80)
        faces.append(fc[keep])
    F = torch.tensor(np.concatenate(faces), dtype=torch.int32, device="cuda")
    V = torch.tensor(np.c_[Pw, np.ones(len(Pw))], dtype=torch.float32, device="cuda")
    UV = torch.tensor(np.stack([ii.ravel() / w, jj.ravel() / h], 1), dtype=torch.float32, device="cuda")
    clip = (V @ mvp.T)[None]
    rast, _ = dr.rasterize(ctx, clip, F, (H, W))
    uv, _ = dr.interpolate(UV[None], rast, F)
    zc, _ = dr.interpolate(torch.tensor(np.r_[[(Pw - eye) @ f]].T, dtype=torch.float32, device="cuda")[None], rast, F)
    tex = torch.tensor(cv2.resize(imgs[k], (w * 2, h * 2), interpolation=cv2.INTER_AREA), dtype=torch.float32,
                       device="cuda")[None] / 255
    col = dr.texture(tex.contiguous(), uv.contiguous(), filter_mode="linear")[0]
    hit = rast[0, ..., 3] > 0; zk = torch.where(hit, zc[0, ..., 0], torch.full_like(zc[0, ..., 0], 1e9))
    # weight: cameras closer to the surface win (sharper), like A
    dist = torch.tensor(np.linalg.norm(c2w[:3, 3] - eye), device="cuda")
    layers.append((zk, col, hit))
    zbest = torch.minimum(zbest, zk)
for zk, col, hit in layers:
    wk = (hit & (zk < zbest * 1.05 + 0.1)).float()[..., None]
    acc += col * wk; wsum += wk
hole = (wsum[..., 0] == 0).cpu().numpy()
rgb = (acc / wsum.clamp(min=1)).cpu().numpy()
rgb = (np.where(hole[..., None], [1, 0, 1], rgb) * 255).astype(np.uint8)
Image.fromarray(rgb).save(f"{out}/color.png")
Z = np.where(hole, 0, zbest.cpu().numpy()); mm = (np.clip(Z, 0, 16000) * 1000).astype(np.int64)
Image.fromarray(np.stack([mm // 65536, (mm // 256) % 256, mm % 256], -1).astype(np.uint8)).save(f"{out}/depth.png")
print(f"chase render: holes {hole.mean():.0%}")

# ---- GEN3C npz: key 0 = front centre photo (+ DA3 depth), key 1 = this chase render; path front cam → chase
k0 = 0; im0 = imgs[k0]; h0, w0 = im0.shape[:2]
cw = min(w0, int(h0 * W / H)); ch = int(cw * H / W); x0, y0 = (w0 - cw) // 2, (h0 - ch) // 2
img0 = cv2.resize(im0[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_AREA)
s0 = W / cw; K0 = Ks[k0].copy(); K0[0, 2] -= x0; K0[1, 2] -= y0; K0[:2] *= s0
dfull = cv2.resize(depth[k0], (w0, h0), interpolation=cv2.INTER_LINEAR)
dep0 = cv2.resize(dfull[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_NEAREST)
img1 = np.where(hole[..., None], 0, rgb); m1 = (~hole).astype(np.float32)
from scipy.spatial.transform import Slerp
T = 121; s = np.clip(np.arange(T) / 90, 0, 1); s = s * s * (3 - 2 * s)
R0 = np.linalg.inv(E[k0])[:3, :3]; C0 = np.linalg.inv(E[k0])[:3, 3]
sl = Slerp([0, 1], Rotation.from_matrix([R0, Rch]))
w2cs = []
for i in range(T):
    Ri = sl(s[i]).as_matrix(); Ci = (1 - s[i]) * C0 + s[i] * eye
    M = np.eye(4); M[:3, :3] = Ri.T; M[:3, 3] = -Ri.T @ Ci; w2cs.append(M)
Kall = (1 - s)[:, None, None] * K0 + s[:, None, None] * Kch
t_ = lambda im: np.asarray(im, np.float32).transpose(2, 0, 1) / 127.5 - 1
np.savez(f"{out}/gen3c.npz", images_key_frames=np.stack([t_(img0), t_(img1)]).astype(np.float32),
         depth_key_frames=np.stack([dep0, Z])[:, None].astype(np.float32),
         mask_key_frames=np.stack([np.ones((H, W)), m1])[:, None].astype(np.float32),
         K_key_frames=np.stack([K0, Kch]).astype(np.float32), w2cs_key_frames=np.stack([E[k0], w2c_ch]).astype(np.float32),
         w2cs_all=np.stack(w2cs).astype(np.float32), Ks_all=Kall.astype(np.float32))
Image.fromarray(img0).save(f"{out}/key0.png")
json.dump({"log": log, "t_ref": t_ref, "holes": float(hole.mean())}, open(f"{out}/meta.json", "w"))
print("wrote", out)
